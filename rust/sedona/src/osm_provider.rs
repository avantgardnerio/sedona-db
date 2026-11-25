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

//! `sd_osm_nodes('file.osm.pbf')`: the nodes of an OpenStreetMap PBF file as a table.
//!
//! On open, the file's blob headers are walked into an index (each blob's data is
//! skipped, not read). A file sorted by type then id (`Sort.Type_then_ID`) holds all
//! node blobs, then all way blobs, then all relation blobs, so the two boundaries are
//! found by binary search, decoding only a few blobs. The node blobs are then split
//! into one contiguous run per core, balanced by compressed bytes, and each run is a
//! partition emitting one batch per blob.
//!
//! Sizes go to the `log` crate at info level (`RUST_LOG=sedona::osm_provider=info`):
//! the index, each partition's share, and per partition its rows, batches and
//! largest batch in memory.
use std::{fmt::Debug, sync::Arc, time::Instant};

use arrow_array::{Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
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
use osmpbf::{BlobReader, BlobType, ByteOffset, Element, PrimitiveBlock};

const MB: f64 = 1024.0 * 1024.0;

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

#[derive(Debug, Default)]
pub struct OsmNodesFunction {}

impl TableFunctionImpl for OsmNodesFunction {
    fn call(&self, exprs: &[Expr]) -> Result<Arc<dyn TableProvider>> {
        let path = match exprs {
            [Expr::Literal(scalar, _)] => match scalar.cast_to(&DataType::Utf8)? {
                ScalarValue::Utf8(Some(path)) => path,
                _ => return plan_err!("sd_osm_nodes() expected a file path"),
            },
            _ => return plan_err!("sd_osm_nodes() expected 1 literal argument, a file path"),
        };
        let index = Arc::new(BlobIndex::build(&path)?);
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let partitions: Vec<Arc<dyn PartitionStream>> = split(&index, 0..index.ways, cores)
            .into_iter()
            .enumerate()
            .map(|(partition, blobs)| {
                info!(
                    "osm partition {partition}: blobs {}..{} ({}), {:.1} MB compressed",
                    blobs.start,
                    blobs.end,
                    blobs.len(),
                    index.bytes(blobs.clone()) as f64 / MB
                );
                Arc::new(OsmNodes {
                    path: path.clone(),
                    schema: nodes_schema(),
                    index: index.clone(),
                    partition,
                    blobs,
                }) as Arc<dyn PartitionStream>
            })
            .collect();
        Ok(Arc::new(StreamingTable::try_new(
            nodes_schema(),
            partitions,
        )?))
    }
}

fn nodes_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("lat", DataType::Float64, false),
        Field::new("lon", DataType::Float64, false),
    ]))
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

    fn bytes(&self, blobs: std::ops::Range<usize>) -> u64 {
        self.sizes[blobs].iter().map(|&size| size as u64).sum()
    }
}

/// The first blob holding something after `kind` in a type-sorted file, by binary
/// search: blobs before it are all `kind` or earlier, blobs from it on are later.
fn first_blob_past(
    reader: &mut BlobReader<std::io::BufReader<std::fs::File>>,
    offsets: &[u64],
    kind: Kind,
) -> Result<usize> {
    let (mut lo, mut hi) = (0, offsets.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let blob = reader
            .blob_from_offset(ByteOffset(offsets[mid]))
            .map_err(external)?;
        let block = blob.to_primitiveblock().map_err(external)?;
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
fn split(
    index: &BlobIndex,
    blobs: std::ops::Range<usize>,
    parts: usize,
) -> Vec<std::ops::Range<usize>> {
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
struct OsmNodes {
    path: String,
    schema: SchemaRef,
    index: Arc<BlobIndex>,
    partition: usize,
    blobs: std::ops::Range<usize>,
}

impl PartitionStream for OsmNodes {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let batches: Box<dyn Iterator<Item = Result<RecordBatch>> + Send> =
            match BlobReader::seekable_from_path(&self.path) {
                Ok(reader) => Box::new(NodeBatches {
                    reader,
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
struct NodeBatches {
    reader: BlobReader<std::io::BufReader<std::fs::File>>,
    schema: SchemaRef,
    index: Arc<BlobIndex>,
    partition: usize,
    blobs: std::ops::Range<usize>,
    rows: usize,
    batches: usize,
    largest: usize,
    start: Instant,
}

impl Iterator for NodeBatches {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let Some(blob) = self.blobs.next() else {
            info!(
                "osm partition {} done: {} rows in {} batches, largest batch {:.1} MB, {} ms",
                self.partition,
                self.rows,
                self.batches,
                self.largest as f64 / MB,
                self.start.elapsed().as_millis()
            );
            return None;
        };
        let batch = node_batch(&mut self.reader, self.index.offsets[blob], &self.schema);
        if let Ok(batch) = &batch {
            self.rows += batch.num_rows();
            self.batches += 1;
            self.largest = self.largest.max(batch.get_array_memory_size());
        }
        Some(batch)
    }
}

/// The nodes in the blob at `offset`.
fn node_batch(
    reader: &mut BlobReader<std::io::BufReader<std::fs::File>>,
    offset: u64,
    schema: &SchemaRef,
) -> Result<RecordBatch> {
    let block = reader
        .blob_from_offset(ByteOffset(offset))
        .map_err(external)?
        .to_primitiveblock()
        .map_err(external)?;
    let (mut ids, mut lats, mut lons) = (Vec::new(), Vec::new(), Vec::new());
    block.for_each_element(|element| match element {
        Element::DenseNode(node) => {
            ids.push(node.id());
            lats.push(node.lat());
            lons.push(node.lon());
        }
        Element::Node(node) => {
            ids.push(node.id());
            lats.push(node.lat());
            lons.push(node.lon());
        }
        _ => {}
    });
    Ok(RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Float64Array::from(lats)),
            Arc::new(Float64Array::from(lons)),
        ],
    )?)
}

fn external(e: osmpbf::Error) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}
