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

//! `sd_osm_nodes('file.osm.pbf')`, `sd_osm_ways('file.osm.pbf')` and
//! `sd_osm_relations('file.osm.pbf')`: the nodes, ways and relations of an
//! OpenStreetMap PBF file as tables.
//!
//! On open, the file's blob headers are walked into an index (each blob's data is
//! skipped, not read). A file sorted by type then id (`Sort.Type_then_ID`) holds all
//! node blobs, then all way blobs, then all relation blobs, so the two boundaries are
//! found by binary search, decoding only a few blobs. A table's blobs are then split
//! into one contiguous run per core, balanced by compressed bytes, and each run is a
//! partition emitting one batch per blob. A table never reads another table's blobs.
//!
//! Only the projected columns are built: a query that doesn't select `refs` never
//! collects node ids, one that doesn't select `tags` never decodes a string table,
//! and `count(*)` only counts. The scan records `output_rows` and `elapsed_compute`
//! per partition for `EXPLAIN ANALYZE`.
//!
//! Sizes go to the `log` crate at info level (`RUST_LOG=sedona::osm_provider=info`):
//! the index, each partition's share, and per partition its rows, batches and
//! largest batch in memory.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::{fmt::Debug, ops::Range, sync::Arc, time::Instant};

use arrow_array::builder::{Int64Builder, Int8Builder, ListBuilder, StringBuilder};
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, DictionaryArray, Float64Array, Int64Array, MapArray, RecordBatch, RecordBatchOptions,
    StringArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableFunctionImpl, TableProvider};
use datafusion::common::Result;
use datafusion::datasource::TableType;
use datafusion::execution::context::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PhysicalExpr, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion::prelude::Expr;
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{plan_err, DataFusionError, ScalarValue};
use log::info;
use osmpbf::{BlobReader, BlobType, ByteOffset, PrimitiveBlock, RelMemberType};

const MB: f64 = 1024.0 * 1024.0;

type Reader = BlobReader<std::io::BufReader<std::fs::File>>;

/// Every data blob in a file, in file order, as parallel arrays.
#[derive(Debug)]
struct BlobIndex {
    /// Where each blob starts (its header), for seeking.
    offsets: Vec<u64>,
    /// Each blob's compressed data size.
    sizes: Vec<u32>,
    /// The first way blob and the first relation blob; nodes are `0..ways`.
    ways: usize,
    relations: usize,
}

/// Which of the file's tables a function reads.
#[derive(Debug, Clone, Copy)]
enum Table {
    Nodes,
    Ways,
    Relations,
}

#[derive(Debug)]
pub struct OsmTableFunction {
    table: Table,
}

impl OsmTableFunction {
    pub fn nodes() -> Self {
        Self {
            table: Table::Nodes,
        }
    }

    pub fn ways() -> Self {
        Self { table: Table::Ways }
    }

    pub fn relations() -> Self {
        Self {
            table: Table::Relations,
        }
    }
}

/// The node ids where `sd_osm_nodes(path)`'s partitions after the first begin.
/// The node blobs of a sorted file are in id order, so partition `p` holds ids
/// in `[cuts[p-1], cuts[p])`: these are the cuts that range-partition anything
/// keyed by node id the same way. One blob decode per partition.
pub fn node_partition_cuts(path: &str) -> Result<Vec<i64>> {
    partition_cuts(path, Table::Nodes)
}

/// The way ids where `sd_osm_ways(path)`'s partitions after the first begin,
/// as [`node_partition_cuts`] is for nodes.
pub fn way_partition_cuts(path: &str) -> Result<Vec<i64>> {
    partition_cuts(path, Table::Ways)
}

fn partition_cuts(path: &str, table: Table) -> Result<Vec<i64>> {
    let index = BlobIndex::build(path)?;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut reader = BlobReader::seekable_from_path(path).map_err(external)?;
    let mut cuts = Vec::new();
    for blobs in split(&index, table.blobs(&index), cores).iter().skip(1) {
        let block = read_block(&mut reader, index.offsets[blobs.start])?;
        match table.first_id(&block) {
            Some(id) => cuts.push(id),
            None => return plan_err!("blob {} holds no {table:?}", blobs.start),
        }
    }
    Ok(cuts)
}

impl TableFunctionImpl for OsmTableFunction {
    fn call(&self, exprs: &[Expr]) -> Result<Arc<dyn TableProvider>> {
        let name = self.table.function_name();
        let path = match exprs {
            [Expr::Literal(scalar, _)] => match scalar.cast_to(&DataType::Utf8)? {
                ScalarValue::Utf8(Some(path)) => path,
                _ => return plan_err!("{name}() expected a file path"),
            },
            _ => return plan_err!("{name}() expected 1 literal argument, a file path"),
        };
        let index = Arc::new(BlobIndex::build(&path)?);
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let partitions = split(&index, self.table.blobs(&index), cores);
        for (partition, blobs) in partitions.iter().enumerate() {
            info!(
                "osm {name} partition {partition}: blobs {}..{} ({}), {:.1} MB compressed",
                blobs.start,
                blobs.end,
                blobs.len(),
                index.bytes(blobs.clone()) as f64 / MB
            );
        }
        Ok(Arc::new(OsmTable {
            path,
            table: self.table,
            index,
            partitions,
        }))
    }
}

/// One of a file's tables, with its blobs already split into partitions.
#[derive(Debug)]
struct OsmTable {
    path: String,
    table: Table,
    index: Arc<BlobIndex>,
    partitions: Vec<Range<usize>>,
}

#[async_trait]
impl TableProvider for OsmTable {
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }

    fn table_type(&self) -> TableType {
        TableType::View
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let schema = self.table.schema();
        let projection = projection
            .cloned()
            .unwrap_or_else(|| (0..schema.fields().len()).collect());
        Ok(Arc::new(OsmScanExec::new(self, projection)?))
    }
}

/// Reads one table's partitions, building only the projected columns.
#[derive(Debug)]
struct OsmScanExec {
    path: String,
    table: Table,
    index: Arc<BlobIndex>,
    partitions: Vec<Range<usize>>,
    /// The table's columns this scan outputs, in output order.
    projection: Vec<usize>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    progress: Arc<ScanProgress>,
}

impl OsmScanExec {
    fn new(table: &OsmTable, projection: Vec<usize>) -> Result<Self> {
        let schema = Arc::new(table.table.schema().project(&projection)?);
        // A sorted file's blobs are in id order, and so are the elements in
        // each: every partition comes out sorted by id.
        let mut equivalence = EquivalenceProperties::new(schema.clone());
        if let Some(id) = projection.iter().position(|&column| column == 0) {
            let id = Arc::new(Column::new("id", id));
            equivalence.add_ordering([PhysicalSortExpr::new_default(id)]);
        }
        let properties = PlanProperties::new(
            equivalence,
            Partitioning::UnknownPartitioning(table.partitions.len()),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        let columns: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let progress = Arc::new(ScanProgress {
            name: format!("{}[{}]", table.table.function_name(), columns.join(",")),
            total: table
                .partitions
                .iter()
                .map(|p| table.index.bytes(p.clone()))
                .sum(),
            done: AtomicU64::new(0),
        });
        if let Ok(mut scans) = SCANS.lock() {
            scans.push(progress.clone());
        }
        Ok(Self {
            path: table.path.clone(),
            table: table.table,
            index: table.index.clone(),
            partitions: table.partitions.clone(),
            projection,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
            progress,
        })
    }
}

impl DisplayAs for OsmScanExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let columns: Vec<_> = self.schema.fields().iter().map(|f| f.name()).collect();
        write!(
            f,
            "OsmScanExec: {}('{}'), partitions={}, projection={columns:?}",
            self.table.function_name(),
            self.path,
            self.partitions.len()
        )
    }
}

impl ExecutionPlan for OsmScanExec {
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn name(&self) -> &str {
        "OsmScanExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        _: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let Some(blobs) = self.partitions.get(partition) else {
            return plan_err!("OsmScanExec has no partition {partition}");
        };
        let mut want = vec![false; self.table.schema().fields().len()];
        for &column in &self.projection {
            want[column] = true;
        }
        let batches = Batches {
            reader: BlobReader::seekable_from_path(&self.path).map_err(external)?,
            table: self.table,
            want,
            projection: self.projection.clone(),
            schema: self.schema.clone(),
            index: self.index.clone(),
            partition,
            blobs: blobs.clone(),
            metrics: BaselineMetrics::new(&self.metrics, partition),
            progress: self.progress.clone(),
            batches: 0,
            largest: 0,
            start: Instant::now(),
        };
        // Decoding blocks the task; each partition is its own task, so the cores stay busy.
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            futures::stream::iter(batches),
        )))
    }
}

impl Table {
    fn function_name(self) -> &'static str {
        match self {
            Table::Nodes => "sd_osm_nodes",
            Table::Ways => "sd_osm_ways",
            Table::Relations => "sd_osm_relations",
        }
    }

    fn schema(self) -> SchemaRef {
        let fields = match self {
            Table::Nodes => vec![
                Field::new("id", DataType::Int64, false),
                Field::new("lat", DataType::Float64, false),
                Field::new("lon", DataType::Float64, false),
                Field::new("tags", DataType::Map(tag_entries_field(), false), false),
            ],
            Table::Ways => vec![
                Field::new("id", DataType::Int64, false),
                Field::new("refs", list(DataType::Int64), false),
                Field::new("tags", DataType::Map(tag_entries_field(), false), false),
            ],
            // Members in order, as three lists: type (MEMBER_NODE, MEMBER_WAY,
            // MEMBER_RELATION), id, role.
            Table::Relations => vec![
                Field::new("id", DataType::Int64, false),
                Field::new("tags", DataType::Map(tag_entries_field(), false), false),
                Field::new("member_types", list(DataType::Int8), false),
                Field::new("member_refs", list(DataType::Int64), false),
                Field::new("member_roles", list(DataType::Utf8), false),
            ],
        };
        Arc::new(Schema::new(fields))
    }

    /// The first id of this table's elements in a block.
    fn first_id(self, block: &PrimitiveBlock) -> Option<i64> {
        let mut groups = block.groups();
        match self {
            Table::Nodes => groups.find_map(|group| {
                group
                    .dense_nodes()
                    .map(|node| node.id())
                    .chain(group.nodes().map(|node| node.id()))
                    .next()
            }),
            Table::Ways => groups.find_map(|group| group.ways().map(|way| way.id()).next()),
            Table::Relations => {
                groups.find_map(|group| group.relations().map(|relation| relation.id()).next())
            }
        }
    }

    fn blobs(self, index: &BlobIndex) -> Range<usize> {
        match self {
            Table::Nodes => 0..index.ways,
            Table::Ways => index.ways..index.relations,
            Table::Relations => index.relations..index.offsets.len(),
        }
    }

    /// The rows of this table in one decoded block: their count, and the columns
    /// `want` asks for (by the table's column order), `None` for the rest.
    fn columns(self, block: &PrimitiveBlock, want: &[bool]) -> (usize, Vec<Option<ArrayRef>>) {
        match self {
            Table::Nodes => node_columns(block, want),
            Table::Ways => way_columns(block, want),
            Table::Relations => relation_columns(block, want),
        }
    }
}

impl BlobIndex {
    fn build(path: &str) -> Result<Self> {
        let start = Instant::now();
        let mut reader = BlobReader::seekable_from_path(path).map_err(external)?;
        let (mut offsets, mut sizes) = (Vec::new(), Vec::new());
        while let Some(next) = reader.next_header_skip_blob() {
            let (header, offset) = next.map_err(external)?;
            if header.blob_type() == BlobType::OsmData {
                offsets.push(offset.expect("seekable reader has offsets").0);
                sizes.push(header.get_blob_size() as u32);
            }
        }
        let ways = first_blob_past(&mut reader, &offsets, Kind::Node)?;
        let relations = first_blob_past(&mut reader, &offsets, Kind::Way)?;
        let index = Self {
            offsets,
            sizes,
            ways,
            relations,
        };
        let blobs = index.offsets.len();
        info!(
            "osm index: {blobs} blobs ({} nodes, {} ways, {} relations), {:.1} MB compressed, \
             index {:.1} KB, built in {} ms",
            index.ways,
            index.relations - index.ways,
            blobs - index.relations,
            index.bytes(0..blobs) as f64 / MB,
            (blobs * (size_of::<u64>() + size_of::<u32>())) as f64 / 1024.0,
            start.elapsed().as_millis()
        );
        Ok(index)
    }

    fn bytes(&self, blobs: Range<usize>) -> u64 {
        self.sizes[blobs].iter().map(|&size| size as u64).sum()
    }
}

/// The first blob holding something after `kind` in a type-sorted file, by binary
/// search: blobs before it are all `kind` or earlier, blobs from it on are later.
fn first_blob_past(reader: &mut Reader, offsets: &[u64], kind: Kind) -> Result<usize> {
    let (mut lo, mut hi) = (0, offsets.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let block = read_block(reader, offsets[mid])?;
        if block_kind(&block) <= kind {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

#[derive(Debug, PartialEq, PartialOrd)]
enum Kind {
    Node,
    Way,
    Relation,
}

/// What a block's first group holds. Sorted files keep one kind per block.
fn block_kind(block: &PrimitiveBlock) -> Kind {
    match block.groups().next() {
        Some(group) if group.ways().next().is_some() => Kind::Way,
        Some(group) if group.relations().next().is_some() => Kind::Relation,
        _ => Kind::Node,
    }
}

/// Splits `blobs` into up to `parts` contiguous runs of about equal compressed bytes.
fn split(index: &BlobIndex, blobs: Range<usize>, parts: usize) -> Vec<Range<usize>> {
    let total = index.bytes(blobs.clone());
    let mut runs = Vec::with_capacity(parts);
    let (mut start, mut sum) = (blobs.start, 0u64);
    for blob in blobs.clone() {
        sum += index.sizes[blob] as u64;
        if sum * parts as u64 >= total * (runs.len() as u64 + 1) {
            runs.push(start..blob + 1);
            start = blob + 1;
        }
    }
    if start < blobs.end {
        runs.push(start..blobs.end);
    }
    runs
}

/// One partition's blobs, decoded one at a time into batches.
struct Batches {
    reader: Reader,
    table: Table,
    /// Which of the table's columns to build, by the table's column order.
    want: Vec<bool>,
    projection: Vec<usize>,
    schema: SchemaRef,
    index: Arc<BlobIndex>,
    partition: usize,
    blobs: Range<usize>,
    metrics: BaselineMetrics,
    progress: Arc<ScanProgress>,
    batches: usize,
    largest: usize,
    start: Instant,
}

/// How far one scan has read: compressed bytes decoded of its total. Every
/// scan registers one when it's planned; [`scan_progress`] lists them.
#[derive(Debug)]
pub struct ScanProgress {
    pub name: String,
    pub total: u64,
    pub done: AtomicU64,
}

static SCANS: Mutex<Vec<Arc<ScanProgress>>> = Mutex::new(Vec::new());

/// Every scan planned so far, as (name, compressed bytes decoded, total), in
/// the order they were planned.
pub fn scan_progress() -> Vec<(String, u64, u64)> {
    SCANS
        .lock()
        .map(|scans| {
            scans
                .iter()
                .map(|s| (s.name.clone(), s.done.load(Ordering::Relaxed), s.total))
                .collect()
        })
        .unwrap_or_default()
}

impl Iterator for Batches {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let Some(blob) = self.blobs.next() else {
            self.metrics.done();
            info!(
                "osm {} partition {} done: {} rows in {} batches, largest batch {:.1} MB, {} ms",
                self.table.function_name(),
                self.partition,
                self.metrics.output_rows().value(),
                self.batches,
                self.largest as f64 / MB,
                self.start.elapsed().as_millis()
            );
            return None;
        };
        let elapsed = self.metrics.elapsed_compute().clone();
        let timer = elapsed.timer();
        let batch = self.batch(blob);
        timer.done();
        self.progress
            .done
            .fetch_add(self.index.sizes[blob] as u64, Ordering::Relaxed);
        if let Ok(batch) = &batch {
            self.metrics.record_output(batch.num_rows());
            self.batches += 1;
            self.largest = self.largest.max(batch.get_array_memory_size());
        }
        Some(batch)
    }
}

impl Batches {
    fn batch(&mut self, blob: usize) -> Result<RecordBatch> {
        let block = read_block(&mut self.reader, self.index.offsets[blob])?;
        let (rows, mut columns) = self.table.columns(&block, &self.want);
        let columns = self
            .projection
            .iter()
            .map(|&column| columns[column].take().expect("projected column was built"))
            .collect();
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &options,
        )?)
    }
}

fn read_block(reader: &mut Reader, offset: u64) -> Result<PrimitiveBlock> {
    reader
        .blob_from_offset(ByteOffset(offset))
        .map_err(external)?
        .to_primitiveblock()
        .map_err(external)
}

/// Node columns: 0 id, 1 lat, 2 lon, 3 tags.
fn node_columns(block: &PrimitiveBlock, want: &[bool]) -> (usize, Vec<Option<ArrayRef>>) {
    let mut rows = 0;
    let (mut ids, mut lats, mut lons) = (Vec::new(), Vec::new(), Vec::new());
    let mut tags = Tags::default();
    for group in block.groups() {
        // Sorted files write nodes as DenseNodes; plain nodes are allowed too.
        for node in group.dense_nodes() {
            rows += 1;
            if want[0] {
                ids.push(node.id());
            }
            if want[1] {
                lats.push(node.lat());
            }
            if want[2] {
                lons.push(node.lon());
            }
            if want[3] {
                tags.append(node.raw_tags());
            }
        }
        for node in group.nodes() {
            rows += 1;
            if want[0] {
                ids.push(node.id());
            }
            if want[1] {
                lats.push(node.lat());
            }
            if want[2] {
                lons.push(node.lon());
            }
            if want[3] {
                tags.append(node.raw_tags().map(|(k, v)| (k as i32, v as i32)));
            }
        }
    }
    let columns = vec![
        want[0].then(|| Arc::new(Int64Array::from(ids)) as ArrayRef),
        want[1].then(|| Arc::new(Float64Array::from(lats)) as ArrayRef),
        want[2].then(|| Arc::new(Float64Array::from(lons)) as ArrayRef),
        want[3].then(|| tags.finish(string_dictionary(block.raw_stringtable()))),
    ];
    (rows, columns)
}

/// Way columns: 0 id, 1 refs, 2 tags.
fn way_columns(block: &PrimitiveBlock, want: &[bool]) -> (usize, Vec<Option<ArrayRef>>) {
    let mut rows = 0;
    let mut ids = Vec::new();
    let mut refs = ListBuilder::new(Int64Builder::new());
    let mut tags = Tags::default();
    for way in block.groups().flat_map(|group| group.ways()) {
        rows += 1;
        if want[0] {
            ids.push(way.id());
        }
        if want[1] {
            for node in way.refs() {
                refs.values().append_value(node);
            }
            refs.append(true);
        }
        if want[2] {
            tags.append(way.raw_tags().map(|(k, v)| (k as i32, v as i32)));
        }
    }
    let columns = vec![
        want[0].then(|| Arc::new(Int64Array::from(ids)) as ArrayRef),
        want[1].then(|| Arc::new(refs.finish()) as ArrayRef),
        want[2].then(|| tags.finish(string_dictionary(block.raw_stringtable()))),
    ];
    (rows, columns)
}

/// `sd_osm_relations`' member types.
pub const MEMBER_NODE: i8 = 0;
pub const MEMBER_WAY: i8 = 1;
pub const MEMBER_RELATION: i8 = 2;

/// Relation columns: 0 id, 1 tags, 2 member_types, 3 member_refs, 4 member_roles.
fn relation_columns(block: &PrimitiveBlock, want: &[bool]) -> (usize, Vec<Option<ArrayRef>>) {
    let mut rows = 0;
    let mut ids = Vec::new();
    let mut tags = Tags::default();
    let mut types = ListBuilder::new(Int8Builder::new());
    let mut refs = ListBuilder::new(Int64Builder::new());
    let mut roles = ListBuilder::new(StringBuilder::new());
    let strings = block.raw_stringtable();
    for relation in block.groups().flat_map(|group| group.relations()) {
        rows += 1;
        if want[0] {
            ids.push(relation.id());
        }
        if want[1] {
            tags.append(relation.raw_tags().map(|(k, v)| (k as i32, v as i32)));
        }
        if want[2] || want[3] || want[4] {
            for member in relation.members() {
                types.values().append_value(match member.member_type {
                    RelMemberType::Node => MEMBER_NODE,
                    RelMemberType::Way => MEMBER_WAY,
                    RelMemberType::Relation => MEMBER_RELATION,
                });
                refs.values().append_value(member.member_id);
                let role = strings
                    .get(member.role_sid as usize)
                    .map(|r| String::from_utf8_lossy(r));
                roles.values().append_value(role.as_deref().unwrap_or(""));
            }
            types.append(true);
            refs.append(true);
            roles.append(true);
        }
    }
    let columns = vec![
        want[0].then(|| Arc::new(Int64Array::from(ids)) as ArrayRef),
        want[1].then(|| tags.finish(string_dictionary(strings))),
        want[2].then(|| Arc::new(types.finish()) as ArrayRef),
        want[3].then(|| Arc::new(refs.finish()) as ArrayRef),
        want[4].then(|| Arc::new(roles.finish()) as ArrayRef),
    ];
    (rows, columns)
}

/// A list column's type, its items nullable (as the list builders make them).
fn list(item: DataType) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(item, true)))
}

/// A block's string table as the dictionary of its tag maps. Strings are UTF-8 by
/// convention, not by guarantee.
fn string_dictionary(strings: &[Vec<u8>]) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(
        strings.iter().map(|s| String::from_utf8_lossy(s)),
    ))
}

/// A tag map's key/value struct: both sides index the block's string table.
fn tag_entries_field() -> FieldRef {
    let strings = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("key", strings.clone(), false),
            Field::new("value", strings, true),
        ])),
        false,
    ))
}

/// One block's tags as a `Map` of dictionary-encoded strings. The PBF's own string
/// table indexes are kept as the dictionary keys, so no string is copied per element;
/// the block's string table, decoded once, is the dictionary of every key and value.
#[derive(Default)]
struct Tags {
    offsets: Vec<i32>,
    keys: Vec<i32>,
    values: Vec<i32>,
}

impl Tags {
    fn append(&mut self, tags: impl Iterator<Item = (i32, i32)>) {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        for (key, value) in tags {
            self.keys.push(key);
            self.values.push(value);
        }
        self.offsets.push(self.keys.len() as i32);
    }

    fn finish(mut self, dictionary: ArrayRef) -> ArrayRef {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        let keys = DictionaryArray::<Int32Type>::new(self.keys.into(), dictionary.clone());
        let values = DictionaryArray::<Int32Type>::new(self.values.into(), dictionary);
        let DataType::Struct(fields) = tag_entries_field().data_type().clone() else {
            unreachable!("tag entries are a struct")
        };
        let entries = StructArray::new(fields, vec![Arc::new(keys), Arc::new(values)], None);
        Arc::new(MapArray::new(
            tag_entries_field(),
            OffsetBuffer::new(self.offsets.into()),
            entries,
            None,
            false,
        ))
    }
}

fn external(e: osmpbf::Error) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}
