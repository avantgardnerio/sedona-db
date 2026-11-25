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
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{BinaryBuilder, StringBuilder, UInt64Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{Array, ArrayRef, Float64Array, MapArray, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, SortOptions};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, JoinType, NullEquality, Result, ScalarValue};
use datafusion::execution::TaskContext;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::basic::{Compression, ZstdLevel};
use datafusion::parquet::file::properties::WriterProperties;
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
use s2::cellid::CellID;
use s2::latlng::LatLng;
use s2::rect::Rect;
use s2::region::RegionCoverer;

use crate::osm_lines::WayLinesExec;
use crate::osm_provider::{node_partition_cuts, way_partition_cuts};
use crate::range_repartition::OrderedRangeRepartitionExec;

/// The S2 level of the output files' cells (~140 km).
const COARSE_LEVEL: u8 = 6;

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
    let schema = shapes.schema();
    let by_cell = vec![
        PhysicalSortExpr::new_default(col("coarse", &schema)?),
        PhysicalSortExpr::new_default(col("cell", &schema)?),
    ];
    let sorted = sort_each_partition(shapes, by_cell.clone())?;
    let partitions = sorted.output_partitioning().partition_count();
    Ok(Arc::new(OrderedRangeRepartitionExec::try_new(
        sorted,
        by_cell,
        coarse_cuts(partitions),
    )?))
}

/// Writes each output partition of `plan` (from [`way_cells_plan`]) to one
/// Parquet file per level-6 cell under `dir`. Returns the files and rows written.
pub async fn write_cells(
    plan: Arc<dyn ExecutionPlan>,
    ctx: &SessionContext,
    dir: &Path,
) -> Result<(usize, usize)> {
    let streams = execute_stream_partitioned(plan, ctx.task_ctx())?;
    let writers = streams.into_iter().map(|stream| {
        let dir = dir.to_path_buf();
        tokio::spawn(async move { write_partition(stream, &dir).await })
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

/// One line per way: `(way, geometry)`, in way order, in the way scan's ranges.
async fn way_lines(ctx: &SessionContext, path: &str) -> Result<Arc<dyn ExecutionPlan>> {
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

    // (way, pos, node, id, lon, lat) → (way, pos, lon, lat)
    let schema = joined.schema();
    let points: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
        ["way", "pos", "lon", "lat"]
            .iter()
            .map(|name| Ok((col(name, &schema)?, name.to_string())))
            .collect::<Result<Vec<_>>>()?,
        joined,
    )?);
    let schema = points.schema();
    let by_way = vec![
        PhysicalSortExpr::new_default(col("way", &schema)?),
        PhysicalSortExpr::new_default(col("pos", &schema)?),
    ];
    let points = sort_each_partition(points, by_way.clone())?;
    let points = Arc::new(OrderedRangeRepartitionExec::try_new(
        points,
        by_way,
        int64_cuts(way_partition_cuts(path)?),
    )?);
    Ok(Arc::new(WayLinesExec::try_new(points)?))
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

fn sort_each_partition(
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

/// `parts - 1` cuts at level-6 cell boundaries, evenly spaced along the S2
/// curve. They keep each level-6 cell in one partition, but balance only a
/// planet-wide spread: a single region lands in few partitions. Cuts sampled
/// from the data would balance any extract.
fn coarse_cuts(parts: usize) -> Vec<ScalarValue> {
    let bits = 2 * COARSE_LEVEL as u64;
    let cells = 6u64 << bits;
    (1..parts as u64)
        .map(|p| {
            // The index-th level-6 cell along the curve: its face, its position
            // on the face, then the trailing 1 bit that marks the level.
            let index = cells * p / parts as u64;
            let (face, pos) = (index >> bits, index & ((1 << bits) - 1));
            let id = (face << 61) | (pos << (61 - bits)) | (1u64 << (60 - bits));
            ScalarValue::UInt64(Some(id))
        })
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

fn bbox_fields() -> Fields {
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
fn tag_pairs(tags: &MapArray, row: usize) -> Vec<(&str, &str)> {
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
fn is_dropped_boundary(tags: &[(&str, &str)]) -> bool {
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

fn extent(coords: &[f64]) -> [f64; 4] {
    let mut e = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for xy in coords.as_chunks::<2>().0 {
        e[0] = e[0].min(xy[0]);
        e[1] = e[1].min(xy[1]);
        e[2] = e[2].max(xy[0]);
        e[3] = e[3].max(xy[1]);
    }
    e
}

fn tags_to_json(tags: &[(&str, &str)]) -> String {
    let map: serde_json::Map<String, serde_json::Value> = tags
        .iter()
        .map(|(k, v)| (k.to_string(), serde_json::Value::String(v.to_string())))
        .collect();
    serde_json::Value::Object(map).to_string()
}

/// Writes one partition's rows, sorted by `(coarse, cell)`, starting a new file
/// at each new coarse cell.
async fn write_partition(
    mut stream: SendableRecordBatchStream,
    dir: &Path,
) -> Result<(usize, usize)> {
    let file_schema = Arc::new(Schema::new(cell_rows_schema().fields()[1..].to_vec()));
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_max_row_group_row_count(Some(ROW_GROUP_SIZE))
        .set_key_value_metadata(Some(vec![datafusion::parquet::file::metadata::KeyValue::new(
            "geo".to_string(),
            r#"{"version":"1.1.0","primary_column":"geom","columns":{"geom":{"encoding":"WKB","geometry_types":[]}}}"#.to_string(),
        )]))
        .build();
    let (mut files, mut rows) = (0, 0);
    let mut current: Option<(u64, ArrowWriter<File>)> = None;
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
                    writer.close()?;
                }
                let token = CellID(cell).to_token();
                let folder = dir.join(format!("coarse={token}"));
                fs::create_dir_all(&folder)?;
                let file = File::create(folder.join("data_0.parquet"))?;
                current = Some((
                    cell,
                    ArrowWriter::try_new(file, file_schema.clone(), Some(props.clone()))?,
                ));
                files += 1;
            }
            let slice = batch.slice(start, end - start);
            let columns = slice.columns()[1..].to_vec();
            let (_, writer) = current.as_mut().expect("writer just opened");
            writer.write(&RecordBatch::try_new(file_schema.clone(), columns)?)?;
            rows += end - start;
            start = end;
        }
    }
    if let Some((_, writer)) = current.take() {
        writer.close()?;
    }
    Ok((files, rows))
}
