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

//! An OSM file's ways as shapes in level-6 S2 cell files.
//!
//! [`way_cells_plan`] builds the whole pipeline by hand, range-partitioned
//! end to end, with every cut taken from the file's blob index:
//!
//! ```text
//! ways → refs (way, pos, node) → sort by node → route by node id ─┐
//!                                   nodes (already sorted by id) ─┴→ merge join
//!   → (way, pos, lon, lat) → sort by (way, pos) → route by way id → lines
//!   → merge join with the ways' tags (same way ranges) → shapes, one row per level-6 cell
//!   → sort by (coarse, cell) → route by coarse cell
//! ```
//!
//! [`write_cells`] then writes each level-6 cell's rows to
//! `coarse=<token>/data_0.parquet`, sorted by `cell`, the S2 leaf cell of the
//! shape's bbox center, so an area's rows are contiguous. A shape is copied into
//! every level-6 cell its bbox touches; nothing is clipped. Columns match the
//! osmium + DuckDB splitter's: `cell`, `id` (`w…` for lines, `a…` for areas),
//! `bbox`, `tags` as JSON, and `geom` as WKB.
use std::fmt::{self, Formatter};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, StringBuilder, UInt64Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, MapArray, RecordBatch, StringArray, StructArray,
};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, SortOptions};
use bytes::Bytes;
use datafusion::arrow::compute::filter_record_batch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, JoinType, NullEquality, Result, ScalarValue};
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::execution::TaskContext;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::basic::{Compression, ZstdLevel};
use datafusion::parquet::file::properties::WriterProperties;
use datafusion::parquet::schema::types::ColumnPath;
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::{EquivalenceProperties, LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::joins::SortMergeJoinExec;
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    execute_stream_partitioned, DisplayAs, DisplayFormatType, ExecutionPlan,
    ExecutionPlanProperties, PhysicalExpr, PlanProperties, SendableRecordBatchStream,
};
use datafusion::prelude::SessionContext;
use futures::StreamExt;
use object_store::buffered::BufWriter;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use s2::cellid::CellID;
use s2::latlng::LatLng;
use s2::rect::Rect;
use s2::region::RegionCoverer;

use crate::buffer::BufferExec;
use crate::object_storage::ensure_object_store_registered;
use crate::osm_areas::{area_pieces_plan, collect_multipolygons, member_ways};
use crate::osm_lines::WayLinesExec;
use crate::osm_provider::{node_partition_cuts, way_partition_cuts};
use crate::osm_way_nodes::WayNodesExec;
use crate::range_repartition::OrderedRangeRepartitionExec;
use crate::range_sketch::{KeySketchExec, KeyStats};
use crate::tee::tee;
use crate::unordered_range_repartition::UnorderedRangeRepartitionExec;

/// The S2 level of the output files' cells (~140 km).
pub(crate) const COARSE_LEVEL: u8 = 6;

/// Rows per Parquet row group: small, so readers fetch an area's rows by the
/// row groups' statistics on `cell` or `bbox`.
const ROW_GROUP_SIZE: usize = 2000;

/// Closed ways with any of these keys are lines, not areas (as in the osmium
/// export config `osm-export.json`), unless tagged `area=yes`.
const LINEAR_KEYS: [&str; 9] = [
    "highway",
    "railway",
    "waterway",
    "barrier",
    "aeroway",
    "aerialway",
    "power",
    "man_made",
    "route",
];
/// `natural=` values that are lines even when closed.
const LINEAR_NATURAL: [&str; 3] = ["coastline", "cliff", "ridge"];

const WKB_LITTLE_ENDIAN: u8 = 1;
const WKB_POLYGON: u32 = 3;

/// The pipeline from `path` to rows `(coarse, cell, id, bbox, tags, geom)`,
/// each output partition holding whole level-6 cells, sorted by `(coarse, cell)`.
pub async fn way_cells_plan(ctx: &SessionContext, path: &str) -> Result<Arc<dyn ExecutionPlan>> {
    let lines = way_lines(ctx, path).await?;
    let tagged = with_tags(ctx, path, lines).await?;
    let shapes: Arc<dyn ExecutionPlan> = Arc::new(OsmCellRowsExec::try_new(tagged)?);
    route_by_cell(shapes)
}

/// Writes each output partition of `plan` (from one of the `*_cells_plan`s) to
/// one Parquet file per level-6 cell, `<dest>/coarse=<token>/<file_name>`.
/// `dest` is a local directory or an object store URL such as
/// `s3://bucket/prefix`, written with the usual credentials (`AWS_PROFILE`, an
/// instance's role, ...), each file as its own upload. Returns the files and
/// rows written.
pub async fn write_cells(
    plan: Arc<dyn ExecutionPlan>,
    ctx: &SessionContext,
    dest: &str,
    file_name: &str,
) -> Result<(usize, usize)> {
    let (store, prefix) = object_store_at(ctx, dest).await?;
    let streams = execute_stream_partitioned(plan, ctx.task_ctx())?;
    let writers = streams.into_iter().map(|stream| {
        let (store, prefix) = (store.clone(), prefix.clone());
        let file_name = file_name.to_string();
        tokio::spawn(async move { write_partition(stream, store, &prefix, &file_name).await })
    });
    let (mut files, mut rows) = (0, 0);
    for written in futures::future::join_all(writers).await {
        let (f, r) =
            written.map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))??;
        files += f;
        rows += r;
    }
    Ok((files, rows))
}

/// The object store behind `dest` (a local directory or a URL such as
/// `s3://bucket/prefix`), registered with `ctx` as [`write_cells`] does, and
/// the path of `dest` in it.
pub async fn object_store_at(
    ctx: &SessionContext,
    dest: &str,
) -> Result<(Arc<dyn ObjectStore>, ObjectPath)> {
    ensure_object_store_registered(&mut ctx.state(), dest).await?;
    let url = ListingTableUrl::parse(dest)?;
    Ok((ctx.runtime_env().object_store(&url)?, url.prefix().clone()))
}

/// One line per way: `(way, geometry)`, in way order, in the way scan's ranges.
async fn way_lines(ctx: &SessionContext, path: &str) -> Result<Arc<dyn ExecutionPlan>> {
    let points = way_points(ctx, path).await?;
    let points = project(points, &["way", "pos", "lon", "lat"])?;
    Ok(Arc::new(WayLinesExec::try_new(points)?))
}

/// Every way node as `(way, pos, node, lon, lat)`, sorted by `(way, pos)` in
/// each partition and routed into the way scan's ranges.
async fn way_points(ctx: &SessionContext, path: &str) -> Result<Arc<dyn ExecutionPlan>> {
    let refs = ctx
        .sql(&format!(
            "SELECT id AS way, unnest(range(array_length(refs))) AS pos, unnest(refs) AS node \
             FROM sd_osm_ways('{path}')"
        ))
        .await?
        .create_physical_plan()
        .await?;
    let by_node = vec![PhysicalSortExpr::new_default(col("node", &refs.schema())?)];
    let refs = sort_each_partition(refs, by_node.clone())?;
    let refs: Arc<dyn ExecutionPlan> = Arc::new(OrderedRangeRepartitionExec::try_new(
        refs,
        by_node,
        int64_cuts(node_partition_cuts(path)?),
    )?);
    let nodes = ctx
        .sql(&format!("SELECT id, lon, lat FROM sd_osm_nodes('{path}')"))
        .await?
        .create_physical_plan()
        .await?;
    let joined = merge_join(refs, nodes, "node", "id")?;
    let points = project(joined, &["way", "pos", "node", "lon", "lat"])?;
    let schema = points.schema();
    let by_way = vec![
        PhysicalSortExpr::new_default(col("way", &schema)?),
        PhysicalSortExpr::new_default(col("pos", &schema)?),
    ];
    let points = sort_each_partition(points, by_way.clone())?;
    Ok(Arc::new(OrderedRangeRepartitionExec::try_new(
        points,
        by_way,
        int64_cuts(way_partition_cuts(path)?),
    )?))
}

pub(crate) fn project(
    input: Arc<dyn ExecutionPlan>,
    columns: &[&str],
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    Ok(Arc::new(ProjectionExec::try_new(
        columns
            .iter()
            .map(|name| Ok((col(name, &schema)?, name.to_string())))
            .collect::<Result<Vec<_>>>()?,
        input,
    )?))
}

/// The pipeline from `path` to raw OSM ways, `(coarse, cell, id, bbox, refs,
/// lons, lats, tags)`: every way, tagged or not, with its node ids and their
/// coordinates in order, in each level-6 cell it passes through. For consumers
/// that build from OSM elements, not shapes. Partitioned and sorted as
/// [`way_cells_plan`].
pub async fn raw_way_cells_plan(
    ctx: &SessionContext,
    path: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let ways: Arc<dyn ExecutionPlan> = Arc::new(WayLinesExec::nodes(way_points(ctx, path).await?)?);
    let tags = ctx
        .sql(&format!("SELECT id, tags FROM sd_osm_ways('{path}')"))
        .await?
        .create_physical_plan()
        .await?;
    let joined = merge_join(ways, tags, "way", "id")?;
    let ways = project(joined, &["way", "refs", "lons", "lats", "tags"])?;
    let rows: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "RawWayRows",
        ways,
        raw_way_rows_schema(),
        Arc::new(raw_way_rows),
    )?);
    route_by_cell(rows)
}

/// [`raw_way_cells_plan`] with each way's nodes looked up by id in one array
/// of every node's location ([`WayNodesExec`]) instead of sorted, joined and
/// sorted back: no sorts or joins before the one by cell.
pub async fn raw_way_cells_plan_dense(
    ctx: &SessionContext,
    path: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let scan = |sql: String| async move { ctx.sql(&sql).await?.create_physical_plan().await };
    let ways = scan(format!("SELECT id, refs, tags FROM sd_osm_ways('{path}')")).await?;
    let nodes = scan(format!("SELECT id, lat, lon FROM sd_osm_nodes('{path}')")).await?;
    let ways: Arc<dyn ExecutionPlan> = Arc::new(WayNodesExec::try_new(ways, nodes)?);
    let rows: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "RawWayRows",
        ways,
        raw_way_rows_schema(),
        Arc::new(raw_way_rows),
    )?);
    route_by_cell(rows)
}

/// The pipeline from `path` to tagged OSM nodes, `(coarse, cell, id, lon, lat,
/// tags)`, each in the level-6 cell it's in. Partitioned and sorted as
/// [`way_cells_plan`].
pub async fn raw_node_cells_plan(
    ctx: &SessionContext,
    path: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let nodes = ctx
        .sql(&format!(
            "SELECT id, lon, lat, tags FROM sd_osm_nodes('{path}') WHERE cardinality(tags) > 0"
        ))
        .await?
        .create_physical_plan()
        .await?;
    let rows: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "RawNodeRows",
        nodes,
        raw_node_rows_schema(),
        Arc::new(raw_node_rows),
    )?);
    route_by_cell(rows)
}

/// The ways, nodes and areas plans of [`raw_way_cells_plan_dense`],
/// [`raw_node_cells_plan`] and [`crate::osm_areas::raw_area_cells_plan`] from
/// one pass over `path`: relations read first, then one node scan that fills
/// the node array and tees the tagged nodes off to the nodes plan, and one way
/// scan whose ways, with their coordinates, also tee the multipolygons' member
/// ways off to the areas plan. The three must run at once (see [`tee`]).
pub async fn raw_cells_plans_single_pass(
    ctx: &SessionContext,
    path: &str,
) -> Result<[Arc<dyn ExecutionPlan>; 3]> {
    let multipolygons = collect_multipolygons(ctx, path).await?;
    let scan = |sql: String| async move { ctx.sql(&sql).await?.create_physical_plan().await };
    // id, lat, lon first, as the node array reads them; tags for the side.
    let nodes = scan(format!(
        "SELECT id, lat, lon, tags FROM sd_osm_nodes('{path}')"
    ))
    .await?;
    let ns = nodes.schema();
    let tagged_schema = Arc::new(Schema::new(vec![
        ns.field(0).clone(),
        ns.field(2).clone(),
        ns.field(1).clone(),
        ns.field(3).clone(),
    ]));
    let side_schema = tagged_schema.clone();
    let (nodes, tagged) = tee(
        nodes,
        "tagged nodes",
        tagged_schema,
        Arc::new(move |batch| {
            let offsets = batch.column(3).as_map().value_offsets();
            let keep: BooleanArray = offsets.windows(2).map(|w| Some(w[1] > w[0])).collect();
            let kept = filter_record_batch(batch, &keep)?;
            let columns = [0, 2, 1, 3].map(|c| kept.column(c).clone()).to_vec();
            Ok(Some(RecordBatch::try_new(side_schema.clone(), columns)?))
        }),
    );

    let nodes = project(nodes, &["id", "lat", "lon"])?;
    let ways = scan(format!("SELECT id, refs, tags FROM sd_osm_ways('{path}')")).await?;
    let ways: Arc<dyn ExecutionPlan> = Arc::new(WayNodesExec::try_new(ways, nodes)?);
    let members = multipolygons.clone();
    let (ways, member_ways_source) = tee(
        ways.clone(),
        "member ways",
        ways.schema(),
        Arc::new(move |batch| Ok(Some(member_ways(batch, &members)?))),
    );

    let way_rows: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "RawWayRows",
        ways,
        raw_way_rows_schema(),
        Arc::new(raw_way_rows),
    )?);
    let node_rows: Arc<dyn ExecutionPlan> = Arc::new(BatchMapExec::try_new(
        "RawNodeRows",
        tagged,
        raw_node_rows_schema(),
        Arc::new(raw_node_rows),
    )?);
    Ok([
        route_by_cell(way_rows)?,
        route_by_cell(node_rows)?,
        area_pieces_plan(member_ways_source, multipolygons)?,
    ])
}

/// Sorts rows by `(coarse, cell)` and routes them so that each level-6 cell is
/// in one output partition, the partitions cut at equal shares of the rows by a
/// sketch of `coarse` taken on the way into the sort (dense regions spread over
/// many partitions; a cell is never split, as cuts are `coarse` values).
///
/// Two ways, by `SEDONA_ROUTE`: unsorted (the default), rows routed as they
/// come (behind a dam, so the sketch has seen what memory holds) and each
/// output sorted once; or `sorted`, each input partition sorted then merged
/// into its outputs, which spills both the sort and the routing channels when
/// the rows outgrow memory. Planet 261116's ways stage: 912 s unsorted, 1,051 s
/// sorted.
pub(crate) fn route_by_cell(rows: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    if std::env::var("SEDONA_ROUTE").as_deref() != Ok("sorted") {
        return route_by_cell_unsorted(rows);
    }
    let partitions = rows.output_partitioning().partition_count();
    let stats = KeyStats::new(partitions);
    let rows: Arc<dyn ExecutionPlan> =
        Arc::new(KeySketchExec::try_new(rows, "coarse", stats.clone())?);
    let schema = rows.schema();
    let by_cell = vec![
        PhysicalSortExpr::new_default(col("coarse", &schema)?),
        PhysicalSortExpr::new_default(col("cell", &schema)?),
    ];
    let sorted = sort_each_partition(rows, by_cell.clone())?;
    // Every partition holds cells from all over the world, so with bounded
    // channels the outputs would take turns: spill them instead.
    Ok(Arc::new(
        OrderedRangeRepartitionExec::try_new_sketched(sorted, by_cell, stats, partitions)?
            .with_spilled_channels(),
    ))
}

/// [`route_by_cell`] the unsorted way: sketch → dam → route → sort each output.
fn route_by_cell_unsorted(rows: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    let partitions = rows.output_partitioning().partition_count();
    let stats = KeyStats::new(partitions);
    let rows: Arc<dyn ExecutionPlan> =
        Arc::new(KeySketchExec::try_new(rows, "coarse", stats.clone())?);
    let rows: Arc<dyn ExecutionPlan> = Arc::new(BufferExec::new(rows));
    let schema = rows.schema();
    let coarse = PhysicalSortExpr::new_default(col("coarse", &schema)?);
    let routed: Arc<dyn ExecutionPlan> = Arc::new(UnorderedRangeRepartitionExec::try_new(
        rows,
        coarse.clone(),
        stats,
        partitions,
    )?);
    sort_each_partition(
        routed,
        vec![coarse, PhysicalSortExpr::new_default(col("cell", &schema)?)],
    )
}

fn raw_way_rows_schema() -> SchemaRef {
    let list = |item| DataType::List(Arc::new(Field::new_list_field(item, true)));
    Arc::new(Schema::new(vec![
        Field::new("coarse", DataType::UInt64, false),
        Field::new("cell", DataType::UInt64, false),
        Field::new("id", DataType::Int64, false),
        Field::new("bbox", DataType::Struct(bbox_fields()), false),
        Field::new("refs", list(DataType::Int64), false),
        Field::new("lons", list(DataType::Float64), false),
        Field::new("lats", list(DataType::Float64), false),
        Field::new("tags", DataType::Utf8, false),
    ]))
}

/// `(way, refs, lons, lats, tags)` → one row per level-6 cell the way passes
/// through, with its bbox, the leaf cell of the bbox center, and tags as JSON.
fn raw_way_rows(batch: &RecordBatch) -> Result<RecordBatch> {
    let lons = batch.column(2).as_list::<i32>();
    let lats = batch.column(3).as_list::<i32>();
    let tags = batch.column(4).as_map();
    let (mut coarse, mut cells, mut take) = (Vec::new(), Vec::new(), Vec::new());
    let mut bounds: [Vec<f64>; 4] = Default::default();
    let mut json = StringBuilder::new();
    for row in 0..batch.num_rows() {
        let xs = lons.value(row);
        let ys = lats.value(row);
        let (xs, ys) = (
            xs.as_primitive::<arrow_array::types::Float64Type>()
                .values(),
            ys.as_primitive::<arrow_array::types::Float64Type>()
                .values(),
        );
        let coords: Vec<f64> = xs
            .iter()
            .zip(ys.iter())
            .flat_map(|(&x, &y)| [x, y])
            .collect();
        let [xmin, ymin, xmax, ymax] = extent(&coords);
        let cell = CellID::from(LatLng::from_degrees(
            (ymin + ymax) / 2.0,
            (xmin + xmax) / 2.0,
        ))
        .0;
        let tags_json = tags_to_json(&tag_pairs(tags, row));
        for coarse_cell in line_covering(&coords) {
            coarse.push(coarse_cell);
            cells.push(cell);
            take.push(row as u32);
            for (bound, value) in bounds.iter_mut().zip([xmin, ymin, xmax, ymax]) {
                bound.push(value);
            }
            json.append_value(&tags_json);
        }
    }
    let take = arrow_array::UInt32Array::from(take);
    let pick = |column: usize| datafusion::arrow::compute::take(batch.column(column), &take, None);
    let bbox = StructArray::new(
        bbox_fields(),
        bounds
            .into_iter()
            .map(|values| Arc::new(Float64Array::from(values)) as ArrayRef)
            .collect(),
        None,
    );
    Ok(RecordBatch::try_new(
        raw_way_rows_schema(),
        vec![
            Arc::new(arrow_array::UInt64Array::from(coarse)),
            Arc::new(arrow_array::UInt64Array::from(cells)),
            pick(0)?,
            Arc::new(bbox),
            pick(1)?,
            pick(2)?,
            pick(3)?,
            Arc::new(json.finish()),
        ],
    )?)
}

fn raw_node_rows_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("coarse", DataType::UInt64, false),
        Field::new("cell", DataType::UInt64, false),
        Field::new("id", DataType::Int64, false),
        Field::new("lon", DataType::Float64, false),
        Field::new("lat", DataType::Float64, false),
        Field::new("tags", DataType::Utf8, false),
    ]))
}

/// `(id, lon, lat, tags)` → the node's level-6 cell and leaf cell, tags as JSON.
fn raw_node_rows(batch: &RecordBatch) -> Result<RecordBatch> {
    let lons = batch
        .column(1)
        .as_primitive::<arrow_array::types::Float64Type>();
    let lats = batch
        .column(2)
        .as_primitive::<arrow_array::types::Float64Type>();
    let tags = batch.column(3).as_map();
    let (mut coarse, mut cells) = (Vec::new(), Vec::new());
    let mut json = StringBuilder::new();
    for row in 0..batch.num_rows() {
        let cell = CellID::from(LatLng::from_degrees(lats.value(row), lons.value(row)));
        coarse.push(cell.parent(COARSE_LEVEL as u64).0);
        cells.push(cell.0);
        json.append_value(tags_to_json(&tag_pairs(tags, row)));
    }
    Ok(RecordBatch::try_new(
        raw_node_rows_schema(),
        vec![
            Arc::new(arrow_array::UInt64Array::from(coarse)),
            Arc::new(arrow_array::UInt64Array::from(cells)),
            batch.column(0).clone(),
            batch.column(1).clone(),
            batch.column(2).clone(),
            Arc::new(json.finish()),
        ],
    )?)
}

/// A function applied to each batch, with the schema it produces: for
/// per-row transforms (and filters) that need no state across batches.
pub(crate) type BatchFn = Arc<dyn Fn(&RecordBatch) -> Result<RecordBatch> + Send + Sync>;

pub struct BatchMapExec {
    name: &'static str,
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    f: BatchFn,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for BatchMapExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "BatchMapExec({})", self.name)
    }
}

impl BatchMapExec {
    pub(crate) fn try_new(
        name: &'static str,
        input: Arc<dyn ExecutionPlan>,
        schema: SchemaRef,
        f: BatchFn,
    ) -> Result<Self> {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        );
        Ok(Self {
            name,
            input,
            schema,
            f,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for BatchMapExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "BatchMapExec: {}", self.name)
    }
}

impl ExecutionPlan for BatchMapExec {
    fn name(&self) -> &str {
        "BatchMapExec"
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
            return internal_err!("BatchMapExec expects exactly one child");
        };
        Ok(Arc::new(BatchMapExec::try_new(
            self.name,
            input.clone(),
            self.schema.clone(),
            self.f.clone(),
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
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let f = self.f.clone();
        let stream = input.map(move |batch| {
            let timer = metrics.elapsed_compute().timer();
            let out = batch.and_then(|batch| f(&batch));
            timer.done();
            if let Ok(out) = &out {
                metrics.record_output(out.num_rows());
            }
            out
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

/// `(way, geometry, tags)`: the lines joined to their ways' tags. The lines'
/// partitions are the way scan's ranges, in way order, so this is another
/// per-partition merge join.
async fn with_tags(
    ctx: &SessionContext,
    path: &str,
    lines: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let ways = ctx
        .sql(&format!("SELECT id, tags FROM sd_osm_ways('{path}')"))
        .await?
        .create_physical_plan()
        .await?;
    let joined = merge_join(lines, ways, "way", "id")?;
    let schema = joined.schema();
    Ok(Arc::new(ProjectionExec::try_new(
        ["way", "geometry", "tags"]
            .iter()
            .map(|name| Ok((col(name, &schema)?, name.to_string())))
            .collect::<Result<Vec<_>>>()?,
        joined,
    )?))
}

/// Built by hand: the optimizer only knows hash co-partitioning and would
/// shuffle both sides. These are range co-partitioned, which is just as good.
fn merge_join(
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    left_key: &str,
    right_key: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let (l, r) = (
        left.output_partitioning().partition_count(),
        right.output_partitioning().partition_count(),
    );
    if l != r {
        return internal_err!("merge join sides have {l} and {r} partitions, not the same ranges");
    }
    let on = vec![(
        col(left_key, &left.schema())?,
        col(right_key, &right.schema())?,
    )];
    Ok(Arc::new(SortMergeJoinExec::try_new(
        left,
        right,
        on,
        None,
        JoinType::Inner,
        vec![SortOptions::default()],
        NullEquality::NullEqualsNothing,
    )?))
}

pub(crate) fn sort_each_partition(
    input: Arc<dyn ExecutionPlan>,
    by: Vec<PhysicalSortExpr>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let ordering = LexOrdering::new(by)
        .ok_or_else(|| datafusion::error::DataFusionError::Internal("empty ordering".into()))?;
    Ok(Arc::new(
        SortExec::new(ordering, input).with_preserve_partitioning(true),
    ))
}

fn int64_cuts(cuts: Vec<i64>) -> Vec<ScalarValue> {
    cuts.into_iter()
        .map(|id| ScalarValue::Int64(Some(id)))
        .collect()
}

/// `(way, geometry, tags)` → one row per level-6 cell a shape's bbox touches:
/// `(coarse, cell, id, bbox, tags, geom)`. Untagged ways are dropped (osmium's
/// export drops them too); closed ways with area tags become polygons.
#[derive(Debug)]
pub struct OsmCellRowsExec {
    input: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl OsmCellRowsExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let schema = cell_rows_schema();
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        );
        Ok(Self {
            input,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

pub(crate) fn bbox_fields() -> Fields {
    Fields::from(
        ["xmin", "ymin", "xmax", "ymax"]
            .map(|name| Field::new(name, DataType::Float64, false))
            .to_vec(),
    )
}

fn cell_rows_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("coarse", DataType::UInt64, false),
        Field::new("cell", DataType::UInt64, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("bbox", DataType::Struct(bbox_fields()), false),
        Field::new("tags", DataType::Utf8, false),
        Field::new("geom", DataType::Binary, false),
    ]))
}

impl DisplayAs for OsmCellRowsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "OsmCellRowsExec: level {COARSE_LEVEL}")
    }
}

impl ExecutionPlan for OsmCellRowsExec {
    fn name(&self) -> &str {
        "OsmCellRowsExec"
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
            return internal_err!("OsmCellRowsExec expects exactly one child");
        };
        Ok(Arc::new(OsmCellRowsExec::try_new(input.clone())?))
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
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let schema = self.schema.clone();
        let coverer = RegionCoverer {
            min_level: COARSE_LEVEL,
            max_level: COARSE_LEVEL,
            level_mod: 1,
            max_cells: usize::MAX,
        };
        let stream = input.map(move |batch| {
            let timer = metrics.elapsed_compute().timer();
            let out = batch.and_then(|batch| cell_rows(&batch, &schema, &coverer));
            timer.done();
            if let Ok(out) = &out {
                metrics.record_output(out.num_rows());
            }
            out
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

fn cell_rows(
    batch: &RecordBatch,
    schema: &SchemaRef,
    coverer: &RegionCoverer,
) -> Result<RecordBatch> {
    let ways = batch.column(0).as_primitive::<Int64Type>();
    let geometries = batch.column(1).as_binary::<i32>();
    let tags = batch.column(2).as_map();
    let (mut coarse, mut cells) = (UInt64Builder::new(), UInt64Builder::new());
    let (mut ids, mut json) = (StringBuilder::new(), StringBuilder::new());
    let mut bounds: [Vec<f64>; 4] = Default::default();
    let mut geoms = BinaryBuilder::new();
    for row in 0..batch.num_rows() {
        let pairs = tag_pairs(tags, row);
        if pairs.is_empty() || is_dropped_boundary(&pairs) {
            continue;
        }
        let line = geometries.value(row);
        let coords = line_coords(line);
        let (as_line, as_area) = kinds(&coords, &pairs);
        let [xmin, ymin, xmax, ymax] = extent(&coords);
        let center = LatLng::from_degrees((ymin + ymax) / 2.0, (xmin + xmax) / 2.0);
        let cell = CellID::from(center).0;
        let tags_json = tags_to_json(&pairs);
        let mut shapes = Vec::with_capacity(2);
        if as_line {
            shapes.push((
                format!("w{}", ways.value(row)),
                line.to_vec(),
                line_covering(&coords),
            ));
        }
        if as_area {
            let rect = Rect::from_degrees(ymin, xmin, ymax, xmax);
            let covering = coverer.covering(&rect).0.iter().map(|c| c.0).collect();
            shapes.push((
                format!("a{}", 2 * ways.value(row)),
                polygon(&coords),
                covering,
            ));
        }
        for (id, geom, covering) in shapes {
            for coarse_cell in covering {
                coarse.append_value(coarse_cell);
                cells.append_value(cell);
                ids.append_value(&id);
                for (bound, value) in bounds.iter_mut().zip([xmin, ymin, xmax, ymax]) {
                    bound.push(value);
                }
                json.append_value(&tags_json);
                geoms.append_value(&geom);
            }
        }
    }
    let bbox = StructArray::new(
        bbox_fields(),
        bounds
            .into_iter()
            .map(|values| Arc::new(Float64Array::from(values)) as ArrayRef)
            .collect(),
        None,
    );
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(coarse.finish()),
            Arc::new(cells.finish()),
            Arc::new(ids.finish()),
            Arc::new(bbox),
            Arc::new(json.finish()),
            Arc::new(geoms.finish()),
        ],
    )?)
}

/// A row's tags, from the map of dictionary-encoded strings.
pub(crate) fn tag_pairs(tags: &MapArray, row: usize) -> Vec<(&str, &str)> {
    let offsets = tags.value_offsets();
    let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
    let keys = tags.keys().as_dictionary::<Int32Type>();
    let values = tags.values().as_dictionary::<Int32Type>();
    let key_strings = keys.values().as_any().downcast_ref::<StringArray>();
    let value_strings = values.values().as_any().downcast_ref::<StringArray>();
    let (Some(key_strings), Some(value_strings)) = (key_strings, value_strings) else {
        return Vec::new();
    };
    (start..end)
        .map(|i| {
            (
                key_strings.value(keys.keys().value(i) as usize),
                value_strings.value(values.keys().value(i) as usize),
            )
        })
        .collect()
}

/// A WKB LineString's coordinates, x then y, as written by `WayLinesExec`.
fn line_coords(wkb: &[u8]) -> Vec<f64> {
    wkb[9..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect()
}

fn is_closed(coords: &[f64]) -> bool {
    let n = coords.len();
    n >= 8 && coords[0] == coords[n - 2] && coords[1] == coords[n - 1]
}

/// Whether a way is a line, an area, or both, as osmium's export decides with
/// `osm-export.json`. Its `"area_tags": true` makes every tag an area tag, so
/// any closed (tagged) way is an area unless `area=no`; `linear_tags` only
/// decide whether it is also a line, which `area=yes` overrides. Checked
/// against osmium's output for Colorado.
fn kinds(coords: &[f64], tags: &[(&str, &str)]) -> (bool, bool) {
    let linear = |(key, value): &(&str, &str)| {
        LINEAR_KEYS.contains(key) || (*key == "natural" && LINEAR_NATURAL.contains(value))
    };
    let area_value = tags.iter().find(|(key, _)| *key == "area").map(|(_, v)| *v);
    let closed = is_closed(coords);
    let area = closed && area_value != Some("no");
    let line = !area || (tags.iter().any(linear) && area_value != Some("yes"));
    (line, area)
}

/// `boundary=` values that are kept: places, not administrative lines.
const KEPT_BOUNDARIES: [&str; 4] = [
    "national_park",
    "protected_area",
    "aboriginal_lands",
    "forest",
];
/// Keys that keep a shape even if it is also some other boundary.
const KEPT_WITH_BOUNDARY: [&str; 4] = ["natural", "waterway", "highway", "landuse"];

/// Administrative and other boundaries cover whole states and countries;
/// nothing in a cell needs them (the osmium + DuckDB splitter's filter).
pub(crate) fn is_dropped_boundary(tags: &[(&str, &str)]) -> bool {
    let Some((_, boundary)) = tags.iter().find(|(key, _)| *key == "boundary") else {
        return false;
    };
    !KEPT_BOUNDARIES.contains(boundary)
        && !tags.iter().any(|(key, _)| KEPT_WITH_BOUNDARY.contains(key))
}

/// Degrees between points sampled along a segment, well under a level-6 cell
/// (~1.3° across), so a segment can't cross a cell without a sample in it.
const SAMPLE_DEGREES: f64 = 0.25;

/// The level-6 cells a line passes through: those of its vertices and of points
/// sampled along each segment. Covering its bbox instead would copy a long
/// diagonal line into every cell of the rectangle around it.
fn line_covering(coords: &[f64]) -> Vec<u64> {
    let mut cells = Vec::new();
    let mut add = |lon: f64, lat: f64| {
        cells.push(
            CellID::from(LatLng::from_degrees(lat, lon))
                .parent(COARSE_LEVEL as u64)
                .0,
        );
    };
    let points = coords.as_chunks::<2>().0;
    for pair in points.windows(2) {
        let ([x0, y0], [x1, y1]) = (pair[0], pair[1]);
        let steps = ((x1 - x0).abs().max((y1 - y0).abs()) / SAMPLE_DEGREES).ceil() as usize;
        for step in 0..steps.max(1) {
            let t = step as f64 / steps.max(1) as f64;
            add(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        }
    }
    if let Some(last) = points.last() {
        add(last[0], last[1]);
    }
    cells.sort_unstable();
    cells.dedup();
    cells
}

fn polygon(coords: &[f64]) -> Vec<u8> {
    let mut wkb = Vec::with_capacity(13 + coords.len() * 8);
    wkb.push(WKB_LITTLE_ENDIAN);
    wkb.extend_from_slice(&WKB_POLYGON.to_le_bytes());
    wkb.extend_from_slice(&1u32.to_le_bytes());
    wkb.extend_from_slice(&((coords.len() / 2) as u32).to_le_bytes());
    for value in coords {
        wkb.extend_from_slice(&value.to_le_bytes());
    }
    wkb
}

pub(crate) fn extent(coords: &[f64]) -> [f64; 4] {
    let mut e = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for xy in coords.as_chunks::<2>().0 {
        e[0] = e[0].min(xy[0]);
        e[1] = e[1].min(xy[1]);
        e[2] = e[2].max(xy[0]);
        e[3] = e[3].max(xy[1]);
    }
    e
}

pub(crate) fn tags_to_json(tags: &[(&str, &str)]) -> String {
    let map: serde_json::Map<String, serde_json::Value> = tags
        .iter()
        .map(|(k, v)| (k.to_string(), serde_json::Value::String(v.to_string())))
        .collect();
    serde_json::Value::Object(map).to_string()
}

static FILES_WRITTEN: AtomicUsize = AtomicUsize::new(0);
static ROWS_WRITTEN: AtomicUsize = AtomicUsize::new(0);

/// Files opened and rows written by [`write_cells`] so far, across all calls:
/// progress for long runs.
pub fn written() -> (usize, usize) {
    (
        FILES_WRITTEN.load(Ordering::Relaxed),
        ROWS_WRITTEN.load(Ordering::Relaxed),
    )
}

/// Writes one partition's rows, sorted by `(coarse, cell)`, starting a new file
/// at each new coarse cell. The `coarse` column becomes the folder name.
async fn write_partition(
    mut stream: SendableRecordBatchStream,
    store: Arc<dyn ObjectStore>,
    prefix: &ObjectPath,
    file_name: &str,
) -> Result<(usize, usize)> {
    let file_schema = Arc::new(Schema::new(stream.schema().fields()[1..].to_vec()));
    // Dictionaries only for tags, which repeat: coordinates, refs, ids and
    // cells almost never do, and building a dictionary for them only to give
    // up on it was ~8% of the ways stage's CPU.
    let mut props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_row_count(Some(ROW_GROUP_SIZE))
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled(ColumnPath::from("tags"), true);
    if file_schema.column_with_name("geom").is_some() {
        props = props.set_key_value_metadata(Some(vec![
            datafusion::parquet::file::metadata::KeyValue::new(
                "geo".to_string(),
                r#"{"version":"1.1.0","primary_column":"geom","columns":{"geom":{"encoding":"WKB","geometry_types":[]}}}"#.to_string(),
            ),
        ]));
    }
    let props = props.build();
    let (mut files, mut rows) = (0, 0);
    // The largest row group's bytes so far, shared by this partition's files.
    let mut capacity = 0;
    let mut current: Option<(u64, CellFile)> = None;
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let coarse = batch
            .column(0)
            .as_primitive::<arrow_array::types::UInt64Type>();
        let mut start = 0;
        while start < batch.num_rows() {
            let cell = coarse.value(start);
            let mut end = start + 1;
            while end < batch.num_rows() && coarse.value(end) == cell {
                end += 1;
            }
            if current.as_ref().map(|(c, _)| *c) != Some(cell) {
                if let Some((_, writer)) = current.take() {
                    writer.close(&mut capacity).await?;
                }
                let token = CellID(cell).to_token();
                let path = prefix
                    .clone()
                    .join(format!("coarse={token}").as_str())
                    .join(file_name);
                let file = BufWriter::new(store.clone(), path);
                current = Some((
                    cell,
                    CellFile::try_new(file, file_schema.clone(), props.clone(), capacity)?,
                ));
                files += 1;
                FILES_WRITTEN.fetch_add(1, Ordering::Relaxed);
            }
            let slice = batch.slice(start, end - start);
            let columns = slice.columns()[1..].to_vec();
            let (_, writer) = current.as_mut().expect("writer just opened");
            writer
                .write(
                    &RecordBatch::try_new(file_schema.clone(), columns)?,
                    &mut capacity,
                )
                .await?;
            rows += end - start;
            ROWS_WRITTEN.fetch_add(end - start, Ordering::Relaxed);
            start = end;
        }
    }
    if let Some((_, writer)) = current.take() {
        writer.close(&mut capacity).await?;
    }
    Ok((files, rows))
}

/// A cell file being written: what `AsyncArrowWriter` does, except that each
/// row group is encoded into a buffer allocated at the largest row group's size
/// so far (`capacity`), not grown from empty by doubling, and handed to the
/// upload as is.
struct CellFile {
    writer: ArrowWriter<Vec<u8>>,
    upload: BufWriter,
}

impl CellFile {
    fn try_new(
        upload: BufWriter,
        schema: SchemaRef,
        props: WriterProperties,
        capacity: usize,
    ) -> Result<Self> {
        let writer = ArrowWriter::try_new(Vec::with_capacity(capacity), schema, Some(props))?;
        Ok(Self { writer, upload })
    }

    async fn write(&mut self, batch: &RecordBatch, capacity: &mut usize) -> Result<()> {
        let before = self.writer.flushed_row_groups().len();
        self.writer.write(batch)?;
        if self.writer.flushed_row_groups().len() != before {
            self.send(capacity).await?;
        }
        Ok(())
    }

    async fn close(mut self, capacity: &mut usize) -> Result<()> {
        self.writer.finish()?;
        self.send(capacity).await?;
        tokio::io::AsyncWriteExt::shutdown(&mut self.upload).await?;
        Ok(())
    }

    /// The bytes encoded so far to the upload, in a fresh buffer's place.
    async fn send(&mut self, capacity: &mut usize) -> Result<()> {
        let encoded = std::mem::replace(self.writer.inner_mut(), Vec::with_capacity(*capacity));
        *capacity = (*capacity).max(encoded.len());
        self.upload.put(Bytes::from(encoded)).await?;
        Ok(())
    }
}
