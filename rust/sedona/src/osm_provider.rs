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

//! `sd_osm_nodes('file.osm.pbf')` and `sd_osm_ways('file.osm.pbf')`: the nodes and
//! the ways of an OpenStreetMap PBF file as tables.
//!
//! On open, the file's blob headers are walked into an index (each blob's data is
//! skipped, not read). A file sorted by type then id (`Sort.Type_then_ID`) holds all
//! node blobs, then all way blobs, then all relation blobs, so the two boundaries are
//! found by binary search, decoding only a few blobs. A table's blobs are then split
//! into one contiguous run per core, balanced by compressed bytes, and each run is a
//! partition emitting one batch per blob. A table never reads another table's blobs.
//!
//! Sizes go to the `log` crate at info level (`RUST_LOG=sedona::osm_provider=info`):
//! the index, each partition's share, and per partition its rows, batches and
//! largest batch in memory.
use std::{fmt::Debug, ops::Range, sync::Arc, time::Instant};

use arrow_array::builder::{Int64Builder, ListBuilder};
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, DictionaryArray, Float64Array, Int64Array, MapArray, RecordBatch, StringArray,
    StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use datafusion::catalog::streaming::StreamingTable;
use datafusion::catalog::{TableFunctionImpl, TableProvider};
use datafusion::common::Result;
use datafusion::execution::context::TaskContext;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::PartitionStream;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::prelude::Expr;
use datafusion_common::{plan_err, DataFusionError, ScalarValue};
use log::info;
use osmpbf::{BlobReader, BlobType, ByteOffset, PrimitiveBlock};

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
        let schema = self.table.schema();
        let partitions: Vec<Arc<dyn PartitionStream>> =
            split(&index, self.table.blobs(&index), cores)
                .into_iter()
                .enumerate()
                .map(|(partition, blobs)| {
                    info!(
                        "osm {name} partition {partition}: blobs {}..{} ({}), {:.1} MB compressed",
                        blobs.start,
                        blobs.end,
                        blobs.len(),
                        index.bytes(blobs.clone()) as f64 / MB
                    );
                    Arc::new(OsmPartition {
                        path: path.clone(),
                        table: self.table,
                        schema: schema.clone(),
                        index: index.clone(),
                        partition,
                        blobs,
                    }) as Arc<dyn PartitionStream>
                })
                .collect();
        Ok(Arc::new(StreamingTable::try_new(schema, partitions)?))
    }
}

impl Table {
    fn function_name(self) -> &'static str {
        match self {
            Table::Nodes => "sd_osm_nodes",
            Table::Ways => "sd_osm_ways",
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
                Field::new(
                    "refs",
                    DataType::List(Arc::new(Field::new_list_field(DataType::Int64, true))),
                    false,
                ),
                Field::new("tags", DataType::Map(tag_entries_field(), false), false),
            ],
        };
        Arc::new(Schema::new(fields))
    }

    fn blobs(self, index: &BlobIndex) -> Range<usize> {
        match self {
            Table::Nodes => 0..index.ways,
            Table::Ways => index.ways..index.relations,
        }
    }

    /// The rows of this table in one decoded block, as columns.
    fn columns(self, block: &PrimitiveBlock) -> Vec<ArrayRef> {
        match self {
            Table::Nodes => node_columns(block),
            Table::Ways => way_columns(block),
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

#[derive(Debug)]
struct OsmPartition {
    path: String,
    table: Table,
    schema: SchemaRef,
    index: Arc<BlobIndex>,
    partition: usize,
    blobs: Range<usize>,
}

impl PartitionStream for OsmPartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let batches: Box<dyn Iterator<Item = Result<RecordBatch>> + Send> =
            match BlobReader::seekable_from_path(&self.path) {
                Ok(reader) => Box::new(Batches {
                    reader,
                    table: self.table,
                    schema: self.schema.clone(),
                    index: self.index.clone(),
                    partition: self.partition,
                    blobs: self.blobs.clone(),
                    rows: 0,
                    batches: 0,
                    largest: 0,
                    start: Instant::now(),
                }),
                Err(e) => Box::new(std::iter::once(Err(external(e)))),
            };
        // Decoding blocks the task; each partition is its own task, so the cores stay busy.
        Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            futures::stream::iter(batches),
        ))
    }
}

/// One partition's blobs, decoded one at a time into batches.
struct Batches {
    reader: Reader,
    table: Table,
    schema: SchemaRef,
    index: Arc<BlobIndex>,
    partition: usize,
    blobs: Range<usize>,
    rows: usize,
    batches: usize,
    largest: usize,
    start: Instant,
}

impl Iterator for Batches {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let Some(blob) = self.blobs.next() else {
            info!(
                "osm {} partition {} done: {} rows in {} batches, largest batch {:.1} MB, {} ms",
                self.table.function_name(),
                self.partition,
                self.rows,
                self.batches,
                self.largest as f64 / MB,
                self.start.elapsed().as_millis()
            );
            return None;
        };
        let batch = read_block(&mut self.reader, self.index.offsets[blob]).and_then(|block| {
            Ok(RecordBatch::try_new(
                self.schema.clone(),
                self.table.columns(&block),
            )?)
        });
        if let Ok(batch) = &batch {
            self.rows += batch.num_rows();
            self.batches += 1;
            self.largest = self.largest.max(batch.get_array_memory_size());
        }
        Some(batch)
    }
}

fn read_block(reader: &mut Reader, offset: u64) -> Result<PrimitiveBlock> {
    reader
        .blob_from_offset(ByteOffset(offset))
        .map_err(external)?
        .to_primitiveblock()
        .map_err(external)
}

fn node_columns(block: &PrimitiveBlock) -> Vec<ArrayRef> {
    let (mut ids, mut lats, mut lons) = (Vec::new(), Vec::new(), Vec::new());
    let mut tags = Tags::default();
    for group in block.groups() {
        // Sorted files write nodes as DenseNodes; plain nodes are allowed too.
        for node in group.dense_nodes() {
            ids.push(node.id());
            lats.push(node.lat());
            lons.push(node.lon());
            tags.append(node.raw_tags());
        }
        for node in group.nodes() {
            ids.push(node.id());
            lats.push(node.lat());
            lons.push(node.lon());
            tags.append(node.raw_tags().map(|(k, v)| (k as i32, v as i32)));
        }
    }
    vec![
        Arc::new(Int64Array::from(ids)),
        Arc::new(Float64Array::from(lats)),
        Arc::new(Float64Array::from(lons)),
        tags.finish(string_dictionary(block.raw_stringtable())),
    ]
}

fn way_columns(block: &PrimitiveBlock) -> Vec<ArrayRef> {
    let mut ids = Vec::new();
    let mut refs = ListBuilder::new(Int64Builder::new());
    let mut tags = Tags::default();
    for way in block.groups().flat_map(|group| group.ways()) {
        ids.push(way.id());
        for node in way.refs() {
            refs.values().append_value(node);
        }
        refs.append(true);
        tags.append(way.raw_tags().map(|(k, v)| (k as i32, v as i32)));
    }
    vec![
        Arc::new(Int64Array::from(ids)),
        Arc::new(refs.finish()),
        tags.finish(string_dictionary(block.raw_stringtable())),
    ]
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
