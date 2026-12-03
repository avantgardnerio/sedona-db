// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! An OSM file's multipolygon relations as area pieces in level-6 S2 cell
//! files (`coarse=<token>/areas.parquet`).
//!
//! [`raw_area_cells_plan`]:
//!
//! ```text
//! relations (collected first: the multipolygons' members, by way)
//! ways → only member ways → WayNodesExec (node locations by id) → a row per (relation, way)
//!   → hash by relation → sort by relation → AreaPiecesExec: rings, cut into pieces
//!   → one row per piece per level-6 cell → sort by (coarse, cell) → route by coarse cell
//! ```
//!
//! A relation's outer and inner member ways are joined into rings by their end
//! nodes (a ring that doesn't close is dropped), outer rings counterclockwise,
//! inner clockwise. A small relation is one piece, whole. A big one (more than
//! [`MAX_POINTS`] points, or wider than [`MAX_EXTENT`]) is cut in two along a
//! grid line ([`GRID`] degrees of lon or lat) near its middle, again and again,
//! so that no piece is too big: Lake Michigan becomes a few thousand pieces,
//! each read only by the cells it touches. Pieces of one relation meet exactly
//! along the cuts, so a reader that unions them gets the relation back.
//!
//! Columns: `cell` (the S2 leaf cell of the piece's bbox center), `id` (the
//! relation's), `piece` (its number within the relation), `bbox`, `tags` as
//! JSON, and the rings: `ring_ends` (each ring's end in the points), `outer`
//! (per ring), `lons` and `lats` (every ring's points in turn, each ring
//! closed: its first point repeated).
use std::collections::HashMap;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use arrow_array::builder::{
    ArrayBuilder, BooleanBuilder, Float64Builder, Int64Builder, ListBuilder, StringBuilder,
    UInt32Builder, UInt64Builder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type, Int8Type};
use arrow_array::{ArrayRef, BooleanArray, Float64Array, RecordBatch, StructArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::compute::{filter_record_batch, take};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PhysicalExpr, PlanProperties, SendableRecordBatchStream,
};
use datafusion::prelude::SessionContext;
use futures::StreamExt;
use log::info;
use s2::cellid::CellID;
use s2::latlng::LatLng;
use s2::rect::Rect;
use s2::region::RegionCoverer;

use crate::osm_cells::{
    bbox_fields, extent, is_dropped_boundary, route_by_cell, sort_each_partition, tag_pairs,
    tags_to_json, BatchMapExec, COARSE_LEVEL,
};
use crate::osm_provider::MEMBER_WAY;
use crate::osm_way_nodes::WayNodesExec;

/// A piece of a relation has at most this many points (unless it's already
/// narrower than a grid step), and is at most this wide, in degrees.
pub const MAX_POINTS: usize = 4096;
pub const MAX_EXTENT: f64 = 0.1;
/// Pieces are cut along multiples of this many degrees of lon or lat.
pub const GRID: f64 = 0.05;

/// The pipeline from `path` to area pieces, `(coarse, cell, id, piece, bbox,
/// tags, ring_ends, outer, lons, lats)`. Partitioned and sorted as
/// [`crate::osm_cells::way_cells_plan`]. Collects the file's relations first.
pub async fn raw_area_cells_plan(
    ctx: &SessionContext,
    path: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let multipolygons = collect_multipolygons(ctx, path).await?;
    let scan = |sql: String| async move { ctx.sql(&sql).await?.create_physical_plan().await };
    let ways = scan(format!("SELECT id, refs, tags FROM sd_osm_ways('{path}')")).await?;
    let nodes = scan(format!("SELECT id, lat, lon FROM sd_osm_nodes('{path}')")).await?;
    let members = multipolygons.clone();
    let ways: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "MemberWays",
        ways.clone(),
        ways.schema(),
        Arc::new(move |batch| member_ways(batch, &members)),
    )?);
    let ways: Arc<dyn ExecutionPlan> = Arc::new(WayNodesExec::try_new(ways, nodes)?);
    area_pieces_plan(ways, multipolygons)
}

/// The file's multipolygon relations, read first: which ways the areas need.
pub(crate) async fn collect_multipolygons(
    ctx: &SessionContext,
    path: &str,
) -> Result<Arc<Multipolygons>> {
    let relations = ctx
        .sql(&format!(
            "SELECT id, tags, member_types, member_refs, member_roles \
             FROM sd_osm_relations('{path}')"
        ))
        .await?
        .collect()
        .await?;
    let multipolygons = Arc::new(Multipolygons::from_batches(&relations));
    info!(
        "osm areas: {} multipolygons, {} member ways",
        multipolygons.relations.len(),
        multipolygons.by_way.len()
    );
    Ok(multipolygons)
}

/// The rows of `batch` (way id first) whose ways are members of a multipolygon.
pub(crate) fn member_ways(batch: &RecordBatch, members: &Multipolygons) -> Result<RecordBatch> {
    let ids = batch.column(0).as_primitive::<Int64Type>();
    let keep: BooleanArray = ids
        .values()
        .iter()
        .map(|id| Some(members.by_way.contains_key(id)))
        .collect();
    Ok(filter_record_batch(batch, &keep)?)
}

/// Member ways with their coordinates ([`WayNodesExec`]'s rows) → area pieces,
/// routed by cell.
pub(crate) fn area_pieces_plan(
    ways: Arc<dyn ExecutionPlan>,
    multipolygons: Arc<Multipolygons>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let members = multipolygons.clone();
    let rows: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "ByRelation",
        ways,
        member_rows_schema(),
        Arc::new(move |batch| member_rows(batch, &members)),
    )?);
    let partitions = rows.output_partitioning().partition_count();
    let by_relation = Partitioning::Hash(vec![col("relation", &rows.schema())?], partitions);
    let rows: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(rows, by_relation)?);
    let schema = rows.schema();
    let rows = sort_each_partition(
        rows,
        vec![
            PhysicalSortExpr::new_default(col("relation", &schema)?),
            PhysicalSortExpr::new_default(col("way", &schema)?),
        ],
    )?;
    let pieces: Arc<dyn ExecutionPlan> = Arc::new(AreaPiecesExec::try_new(rows, multipolygons)?);
    route_by_cell(pieces)
}

/// The file's multipolygon relations: their tags and member ways, and which
/// relations each member way is in.
#[derive(Debug, Default)]
pub(crate) struct Multipolygons {
    relations: HashMap<i64, Multipolygon>,
    by_way: HashMap<i64, Vec<i64>>,
}

#[derive(Debug)]
struct Multipolygon {
    tags: String,
    /// (way, outer), in member order: role `outer` or none is outer, `inner` inner.
    members: Vec<(i64, bool)>,
}

impl Multipolygons {
    /// From `(id, tags, member_types, member_refs, member_roles)` batches: the
    /// relations tagged `type=multipolygon` (but not boundaries nothing needs,
    /// as for ways), with their way members whose roles are outer, inner or none.
    fn from_batches(batches: &[RecordBatch]) -> Self {
        let mut out = Self::default();
        for batch in batches {
            let ids = batch.column(0).as_primitive::<Int64Type>();
            let tags = batch.column(1).as_map();
            let (types, refs, roles) = (
                batch.column(2).as_list::<i32>(),
                batch.column(3).as_list::<i32>(),
                batch.column(4).as_list::<i32>(),
            );
            for row in 0..batch.num_rows() {
                let pairs = tag_pairs(tags, row);
                let multipolygon = pairs
                    .iter()
                    .any(|&(key, value)| key == "type" && value == "multipolygon");
                if !multipolygon || is_dropped_boundary(&pairs) {
                    continue;
                }
                let types = types.value(row);
                let refs = refs.value(row);
                let roles = roles.value(row);
                let (types, refs, roles) = (
                    types.as_primitive::<Int8Type>(),
                    refs.as_primitive::<Int64Type>(),
                    roles.as_string::<i32>(),
                );
                let members: Vec<(i64, bool)> = (0..types.len())
                    .filter(|&m| types.value(m) == MEMBER_WAY)
                    .filter_map(|m| match roles.value(m) {
                        "outer" | "" => Some((refs.value(m), true)),
                        "inner" => Some((refs.value(m), false)),
                        _ => None,
                    })
                    .collect();
                if members.is_empty() {
                    continue;
                }
                let id = ids.value(row);
                for &(way, _) in &members {
                    out.by_way.entry(way).or_default().push(id);
                }
                out.relations.insert(
                    id,
                    Multipolygon {
                        tags: tags_to_json(&pairs),
                        members,
                    },
                );
            }
        }
        for relations in out.by_way.values_mut() {
            relations.sort_unstable();
            relations.dedup();
        }
        out
    }
}

fn member_rows_schema() -> SchemaRef {
    let list = |item| DataType::List(Arc::new(Field::new_list_field(item, true)));
    Arc::new(Schema::new(vec![
        Field::new("relation", DataType::Int64, false),
        Field::new("way", DataType::Int64, false),
        Field::new("refs", list(DataType::Int64), false),
        Field::new("lons", list(DataType::Float64), false),
        Field::new("lats", list(DataType::Float64), false),
    ]))
}

/// `(way, refs, lons, lats, tags)` → a row per relation each way is in:
/// `(relation, way, refs, lons, lats)`.
fn member_rows(batch: &RecordBatch, multipolygons: &Multipolygons) -> Result<RecordBatch> {
    let ways = batch.column(0).as_primitive::<Int64Type>();
    let (mut relations, mut rows) = (Vec::new(), Vec::new());
    for row in 0..batch.num_rows() {
        for &relation in multipolygons
            .by_way
            .get(&ways.value(row))
            .map_or(&[][..], Vec::as_slice)
        {
            relations.push(relation);
            rows.push(row as u32);
        }
    }
    let rows = UInt32Array::from(rows);
    let pick = |column: usize| take(batch.column(column), &rows, None);
    Ok(RecordBatch::try_new(
        member_rows_schema(),
        vec![
            Arc::new(arrow_array::Int64Array::from(relations)),
            pick(0)?,
            pick(1)?,
            pick(2)?,
            pick(3)?,
        ],
    )?)
}

fn pieces_schema() -> SchemaRef {
    let list = |item| DataType::List(Arc::new(Field::new_list_field(item, true)));
    Arc::new(Schema::new(vec![
        Field::new("coarse", DataType::UInt64, false),
        Field::new("cell", DataType::UInt64, false),
        Field::new("id", DataType::Int64, false),
        Field::new("piece", DataType::UInt32, false),
        Field::new("bbox", DataType::Struct(bbox_fields()), false),
        Field::new("tags", DataType::Utf8, false),
        Field::new("ring_ends", list(DataType::UInt32), false),
        Field::new("outer", list(DataType::Boolean), false),
        Field::new("lons", list(DataType::Float64), false),
        Field::new("lats", list(DataType::Float64), false),
    ]))
}

/// `(relation, way, refs, lons, lats)`, sorted by relation in each partition →
/// the relations' pieces, one row per level-6 cell each piece's bbox touches.
#[derive(Debug)]
pub struct AreaPiecesExec {
    input: Arc<dyn ExecutionPlan>,
    multipolygons: Arc<Multipolygons>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl AreaPiecesExec {
    fn try_new(input: Arc<dyn ExecutionPlan>, multipolygons: Arc<Multipolygons>) -> Result<Self> {
        let schema = pieces_schema();
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        );
        Ok(Self {
            input,
            multipolygons,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for AreaPiecesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AreaPiecesExec: rings cut at {GRID}° past {MAX_POINTS} points or {MAX_EXTENT}°"
        )
    }
}

impl ExecutionPlan for AreaPiecesExec {
    fn name(&self) -> &str {
        "AreaPiecesExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("AreaPiecesExec expects exactly one child");
        };
        Ok(Arc::new(AreaPiecesExec::try_new(
            input.clone(),
            self.multipolygons.clone(),
        )?))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, ctx)?;
        let state = Assembler {
            input,
            multipolygons: self.multipolygons.clone(),
            metrics: BaselineMetrics::new(&self.metrics, partition),
            relation: None,
            ways: HashMap::new(),
            out: Pieces::new(),
            done: false,
            counts: Counts::default(),
            partition,
        };
        let stream = futures::stream::unfold(state, |mut s| async move {
            loop {
                if s.done {
                    return None;
                }
                let batch = match s.input.next().await {
                    Some(Ok(batch)) => batch,
                    Some(Err(e)) => {
                        s.done = true;
                        return Some((Err(e), s));
                    }
                    None => {
                        s.done = true;
                        s.finish_relation();
                        s.log();
                        let out = s.emit();
                        return Some((out, s));
                    }
                };
                let elapsed = s.metrics.elapsed_compute().clone();
                let timer = elapsed.timer();
                s.push(&batch);
                timer.done();
                if s.out.rows() > 0 {
                    let out = s.emit();
                    return Some((out, s));
                }
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

/// A member way: its node ids and their locations.
struct Way {
    refs: Vec<i64>,
    points: Vec<[f64; 2]>,
}

/// A ring, closed (its first point repeated), counterclockwise if outer.
#[derive(Clone)]
struct Ring {
    outer: bool,
    points: Vec<[f64; 2]>,
}

#[derive(Default)]
struct Counts {
    relations: usize,
    unassembled: usize,
    pieces: usize,
}

/// One partition's state: the current relation's ways, and pieces not yet emitted.
struct Assembler {
    input: SendableRecordBatchStream,
    multipolygons: Arc<Multipolygons>,
    metrics: BaselineMetrics,
    relation: Option<i64>,
    ways: HashMap<i64, Way>,
    out: Pieces,
    done: bool,
    counts: Counts,
    partition: usize,
}

impl Assembler {
    fn push(&mut self, batch: &RecordBatch) {
        let relations = batch.column(0).as_primitive::<Int64Type>();
        let ways = batch.column(1).as_primitive::<Int64Type>();
        let (refs, lons, lats) = (
            batch.column(2).as_list::<i32>(),
            batch.column(3).as_list::<i32>(),
            batch.column(4).as_list::<i32>(),
        );
        for row in 0..batch.num_rows() {
            let relation = relations.value(row);
            if self.relation != Some(relation) {
                self.finish_relation();
                self.relation = Some(relation);
            }
            let (r, x, y) = (refs.value(row), lons.value(row), lats.value(row));
            let (x, y) = (
                x.as_primitive::<Float64Type>().values(),
                y.as_primitive::<Float64Type>().values(),
            );
            self.ways.insert(
                ways.value(row),
                Way {
                    refs: r.as_primitive::<Int64Type>().values().to_vec(),
                    points: x.iter().zip(y.iter()).map(|(&x, &y)| [x, y]).collect(),
                },
            );
        }
    }

    /// The current relation's pieces, into `out`.
    fn finish_relation(&mut self) {
        let Some(id) = self.relation.take() else {
            return;
        };
        let ways = std::mem::take(&mut self.ways);
        let Some(relation) = self.multipolygons.relations.get(&id) else {
            return;
        };
        self.counts.relations += 1;
        let mut rings = Vec::new();
        for outer in [true, false] {
            let members: Vec<&Way> = relation
                .members
                .iter()
                .filter(|&&(_, o)| o == outer)
                .filter_map(|(way, _)| ways.get(way))
                .collect();
            rings.extend(assemble(&members).into_iter().map(|mut points| {
                if (signed_area(&points) > 0.0) != outer {
                    points.reverse();
                }
                Ring { outer, points }
            }));
        }
        if !rings.iter().any(|r| r.outer) {
            self.counts.unassembled += 1;
            return;
        }
        let mut pieces = Vec::new();
        cut(rings, &mut pieces);
        self.counts.pieces += pieces.len();
        for (piece, rings) in pieces.iter().enumerate() {
            self.out.push(id, piece as u32, &relation.tags, rings);
        }
    }

    fn emit(&mut self) -> Result<RecordBatch> {
        let out = std::mem::replace(&mut self.out, Pieces::new()).finish()?;
        self.metrics.record_output(out.num_rows());
        Ok(out)
    }

    fn log(&self) {
        let c = &self.counts;
        info!(
            "osm areas partition {}: {} relations, {} without a closed outer ring, {} pieces",
            self.partition, c.relations, c.unassembled, c.pieces
        );
    }
}

/// Member ways joined into closed rings by their end nodes, each ring's points
/// closed. Ways that don't make a closed ring are dropped.
fn assemble(ways: &[&Way]) -> Vec<Vec<[f64; 2]>> {
    let mut rings = Vec::new();
    let mut by_end: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut used = vec![false; ways.len()];
    for (w, way) in ways.iter().enumerate() {
        if way.refs.len() < 2 {
            used[w] = true;
            continue;
        }
        if way.refs.first() == way.refs.last() {
            used[w] = true;
            if way.points.len() >= 4 {
                rings.push(way.points.clone());
            }
            continue;
        }
        for end in [way.refs[0], *way.refs.last().expect("two refs")] {
            by_end.entry(end).or_default().push(w);
        }
    }
    for start in 0..ways.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let first = ways[start].refs[0];
        let mut last = *ways[start].refs.last().expect("two refs");
        let mut points = ways[start].points.clone();
        while last != first {
            let next = by_end
                .get(&last)
                .and_then(|candidates| candidates.iter().copied().find(|&w| !used[w]));
            let Some(next) = next else {
                break;
            };
            used[next] = true;
            let way = ways[next];
            if way.refs[0] == last {
                points.extend_from_slice(&way.points[1..]);
                last = *way.refs.last().expect("two refs");
            } else {
                points.extend(way.points.iter().rev().skip(1));
                last = way.refs[0];
            }
        }
        if last == first && points.len() >= 4 {
            rings.push(points);
        }
    }
    rings
}

/// Twice the ring's area, positive counterclockwise (lon east, lat north).
fn signed_area(points: &[[f64; 2]]) -> f64 {
    points
        .windows(2)
        .map(|p| (p[0][0] * p[1][1]) - (p[1][0] * p[0][1]))
        .sum()
}

fn ring_extent(rings: &[Ring]) -> [f64; 4] {
    let mut e = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in rings.iter().flat_map(|r| &r.points) {
        e = [
            e[0].min(p[0]),
            e[1].min(p[1]),
            e[2].max(p[0]),
            e[3].max(p[1]),
        ];
    }
    e
}

/// Cuts rings into pieces (see the module doc): whole if small enough, else in
/// two along the grid line nearest the middle of the longer side, each half
/// cut again.
fn cut(rings: Vec<Ring>, out: &mut Vec<Vec<Ring>>) {
    let [xmin, ymin, xmax, ymax] = ring_extent(&rings);
    let points: usize = rings.iter().map(|r| r.points.len()).sum();
    if points <= MAX_POINTS && xmax - xmin <= MAX_EXTENT && ymax - ymin <= MAX_EXTENT {
        out.push(rings);
        return;
    }
    let along_x = xmax - xmin >= ymax - ymin;
    let (lo, hi) = if along_x { (xmin, xmax) } else { (ymin, ymax) };
    let mut at = ((lo + hi) / 2.0 / GRID).round() * GRID;
    if at <= lo {
        at += GRID;
    }
    if at >= hi {
        at -= GRID;
    }
    if !(lo < at && at < hi) {
        out.push(rings);
        return;
    }
    for below in [true, false] {
        let half: Vec<Ring> = rings
            .iter()
            .filter_map(|r| clip(r, along_x, at, below))
            .collect();
        if half.iter().any(|r| r.outer) {
            cut(half, out);
        }
    }
}

/// A ring clipped to one side of the line x = `at` (`along_x`) or y = `at`:
/// the side below it, or above. None if little or nothing is left.
fn clip(ring: &Ring, along_x: bool, at: f64, below: bool) -> Option<Ring> {
    let axis = usize::from(!along_x);
    let inside = |p: &[f64; 2]| if below { p[axis] <= at } else { p[axis] >= at };
    let mut points: Vec<[f64; 2]> = Vec::new();
    for pair in ring.points.windows(2) {
        let (p, q) = (&pair[0], &pair[1]);
        if inside(p) {
            points.push(*p);
        }
        if inside(p) != inside(q) && p[axis] != at && q[axis] != at {
            points.push(crossing(p, q, axis, at));
        }
    }
    points.dedup();
    if points.len() < 3 {
        return None;
    }
    points.push(points[0]);
    if signed_area(&points).abs() < 1e-18 {
        return None;
    }
    Some(Ring {
        outer: ring.outer,
        points,
    })
}

/// Where segment pq crosses the line, the same whichever way it's walked (so
/// the pieces on both sides of a cut get the same point).
fn crossing(p: &[f64; 2], q: &[f64; 2], axis: usize, at: f64) -> [f64; 2] {
    let (a, b) = if (p[0], p[1]) < (q[0], q[1]) {
        (p, q)
    } else {
        (q, p)
    };
    let other = 1 - axis;
    let t = (at - a[axis]) / (b[axis] - a[axis]);
    let mut point = [0.0; 2];
    point[axis] = at;
    point[other] = a[other] + t * (b[other] - a[other]);
    point
}

/// Output rows being built.
struct Pieces {
    coarse: UInt64Builder,
    cell: UInt64Builder,
    id: Int64Builder,
    piece: UInt32Builder,
    bounds: [Vec<f64>; 4],
    tags: StringBuilder,
    ring_ends: ListBuilder<UInt32Builder>,
    outer: ListBuilder<BooleanBuilder>,
    lons: ListBuilder<Float64Builder>,
    lats: ListBuilder<Float64Builder>,
    coverer: RegionCoverer,
}

impl Pieces {
    fn new() -> Self {
        Self {
            coarse: UInt64Builder::new(),
            cell: UInt64Builder::new(),
            id: Int64Builder::new(),
            piece: UInt32Builder::new(),
            bounds: Default::default(),
            tags: StringBuilder::new(),
            ring_ends: ListBuilder::new(UInt32Builder::new()),
            outer: ListBuilder::new(BooleanBuilder::new()),
            lons: ListBuilder::new(Float64Builder::new()),
            lats: ListBuilder::new(Float64Builder::new()),
            coverer: RegionCoverer {
                min_level: COARSE_LEVEL,
                max_level: COARSE_LEVEL,
                level_mod: 1,
                max_cells: usize::MAX,
            },
        }
    }

    fn rows(&self) -> usize {
        self.id.len()
    }

    /// A piece, copied into every level-6 cell its bbox touches.
    fn push(&mut self, id: i64, piece: u32, tags: &str, rings: &[Ring]) {
        let coords: Vec<f64> = rings
            .iter()
            .flat_map(|r| r.points.iter().flat_map(|p| [p[0], p[1]]))
            .collect();
        let [xmin, ymin, xmax, ymax] = extent(&coords);
        let cell = CellID::from(LatLng::from_degrees(
            (ymin + ymax) / 2.0,
            (xmin + xmax) / 2.0,
        ))
        .0;
        let rect = Rect::from_degrees(ymin, xmin, ymax, xmax);
        for coarse in self.coverer.covering(&rect).0 {
            self.coarse.append_value(coarse.0);
            self.cell.append_value(cell);
            self.id.append_value(id);
            self.piece.append_value(piece);
            for (bound, value) in self.bounds.iter_mut().zip([xmin, ymin, xmax, ymax]) {
                bound.push(value);
            }
            self.tags.append_value(tags);
            let mut end = 0;
            for ring in rings {
                end += ring.points.len() as u32;
                self.ring_ends.values().append_value(end);
                self.outer.values().append_value(ring.outer);
                for p in &ring.points {
                    self.lons.values().append_value(p[0]);
                    self.lats.values().append_value(p[1]);
                }
            }
            self.ring_ends.append(true);
            self.outer.append(true);
            self.lons.append(true);
            self.lats.append(true);
        }
    }

    fn finish(mut self) -> Result<RecordBatch> {
        let bbox = StructArray::new(
            bbox_fields(),
            self.bounds
                .into_iter()
                .map(|values| Arc::new(Float64Array::from(values)) as ArrayRef)
                .collect(),
            None,
        );
        Ok(RecordBatch::try_new(
            pieces_schema(),
            vec![
                Arc::new(self.coarse.finish()),
                Arc::new(self.cell.finish()),
                Arc::new(self.id.finish()),
                Arc::new(self.piece.finish()),
                Arc::new(bbox),
                Arc::new(self.tags.finish()),
                Arc::new(self.ring_ends.finish()),
                Arc::new(self.outer.finish()),
                Arc::new(self.lons.finish()),
                Arc::new(self.lats.finish()),
            ],
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x0: f64, y0: f64, x1: f64, y1: f64, outer: bool) -> Ring {
        let mut points = vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
        if !outer {
            points.reverse();
        }
        Ring { outer, points }
    }

    fn area(pieces: &[Vec<Ring>]) -> f64 {
        pieces
            .iter()
            .flatten()
            .map(|r| signed_area(&r.points) / 2.0)
            .sum()
    }

    #[test]
    fn assembles_rings_from_ways_in_any_direction() {
        let way = |refs: &[i64], points: &[[f64; 2]]| Way {
            refs: refs.to_vec(),
            points: points.to_vec(),
        };
        let a = way(&[1, 2, 3], &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
        let b = way(&[1, 4, 3], &[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
        let open = way(&[7, 8], &[[5.0, 5.0], [6.0, 5.0]]);
        let rings = assemble(&[&a, &b, &open]);
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0].len(), 5);
        assert_eq!(rings[0].first(), rings[0].last());
        assert_eq!(signed_area(&rings[0]).abs(), 2.0);
    }

    #[test]
    fn small_areas_stay_whole() {
        let mut pieces = Vec::new();
        cut(vec![square(0.01, 0.01, 0.04, 0.04, true)], &mut pieces);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0][0].points.len(), 5);
    }

    #[test]
    fn big_areas_are_cut_on_the_grid_and_keep_their_area_and_holes() {
        let lake = vec![
            square(-1.03, 2.01, 0.52, 3.07, true),
            square(-0.2, 2.5, 0.1, 2.6, false),
        ];
        let whole: f64 = lake.iter().map(|r| signed_area(&r.points) / 2.0).sum();
        let mut pieces = Vec::new();
        cut(lake, &mut pieces);
        assert!(pieces.len() > 100);
        assert!((area(&pieces) - whole).abs() < 1e-9);
        for piece in &pieces {
            let [xmin, ymin, xmax, ymax] = ring_extent(piece);
            assert!(xmax - xmin <= MAX_EXTENT + 1e-9 && ymax - ymin <= MAX_EXTENT + 1e-9);
            // Inside the cuts, every edge is a grid line.
            for x in [xmin, xmax] {
                let on_grid = ((x / GRID).round() * GRID - x).abs() < 1e-9;
                assert!(on_grid || x == -1.03 || x == 0.52);
            }
        }
    }
}
