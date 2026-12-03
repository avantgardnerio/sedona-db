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

//! `WayNodesExec`: OSM ways with their nodes' coordinates, by direct lookup.
//!
//! Every node's location goes into one array indexed by node id (8 bytes a
//! node: about 106 GB for the planet's ids), built once from all of the node
//! scan's partitions; then each way partition looks its refs up in it, in way
//! order. This replaces sorting every ref by node id, merge joining with the
//! nodes and sorting back by way, and the merge join for the ways' tags, since
//! the way scan reads refs and tags together.
//!
//! The array is allocated in chunks as ids arrive, so an extract only pays for
//! the id ranges it has, and every chunk is reserved from the session's memory
//! pool, so the pool's limit covers it: it can't spill, so the build fails if
//! the pool can't hold it, and sorts after it spill within what's left. A ref to a node the file doesn't have is dropped, and
//! a way left with no nodes is dropped, as the inner joins did.
use std::fmt::{self, Formatter};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use arrow_array::builder::{Float64Builder, Int64Builder, ListBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::compute::filter;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_datafusion_err, internal_err, DataFusionError, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PhysicalExpr,
    PlanProperties, SendableRecordBatchStream,
};
use futures::{StreamExt, TryStreamExt};
use tokio::sync::OnceCell;

/// Node ids per chunk of the array (4 Ki nodes, 32 KiB): small, so an extract
/// whose ids are spread over the whole range touches little memory.
const CHUNK_BITS: u32 = 12;
/// The largest node id the array takes, exclusive: 2^35, over 34 billion
/// (the planet's ids passed 13 billion in 2026).
const MAX_NODE_ID: u64 = 1 << 35;

/// Way scan columns: id, refs, tags. Node scan columns: id, lat, lon.
const WAY_ID: usize = 0;
const WAY_REFS: usize = 1;
const WAY_TAGS: usize = 2;
const NODE_ID: usize = 0;
const NODE_LAT: usize = 1;
const NODE_LON: usize = 2;

#[derive(Debug)]
pub struct WayNodesExec {
    ways: Arc<dyn ExecutionPlan>,
    nodes: Arc<dyn ExecutionPlan>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    /// Built by whichever partition runs first; the others wait for it.
    /// Emptied when the last partition's ways end.
    locations: Arc<OnceCell<Mutex<Option<Arc<Locations>>>>>,
    /// Way partitions not yet ended.
    remaining: Arc<AtomicUsize>,
}

impl WayNodesExec {
    /// `ways` must be `(id, refs, tags)` and `nodes` `(id, lat, lon)`, each
    /// partition of `ways` in id order. The output is `(way, refs, lons, lats,
    /// tags)`, partitioned as `ways`.
    pub fn try_new(ways: Arc<dyn ExecutionPlan>, nodes: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let list = |item| DataType::List(Arc::new(Field::new_list_field(item, true)));
        let (way_schema, node_schema) = (ways.schema(), nodes.schema());
        let types = |s: &SchemaRef| -> Vec<DataType> {
            s.fields().iter().map(|f| f.data_type().clone()).collect()
        };
        let (int, float) = (DataType::Int64, DataType::Float64);
        if types(&node_schema) != [int.clone(), float.clone(), float.clone()] {
            return internal_err!("WayNodesExec expects nodes (id, lat, lon), got {node_schema:?}");
        }
        if types(&way_schema)[..2] != [int.clone(), list(int.clone())]
            || way_schema.fields().len() != 3
        {
            return internal_err!("WayNodesExec expects ways (id, refs, tags), got {way_schema:?}");
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("way", int.clone(), false),
            Field::new("refs", list(int), false),
            Field::new("lons", list(float.clone()), false),
            Field::new("lats", list(float), false),
            way_schema.field(WAY_TAGS).clone(),
        ]));
        let mut equivalence = EquivalenceProperties::new(schema.clone());
        equivalence.add_ordering([PhysicalSortExpr::new_default(Arc::new(Column::new(
            "way", 0,
        )))]);
        let properties = PlanProperties::new(
            equivalence,
            ways.output_partitioning().clone(),
            ways.pipeline_behavior(),
            ways.boundedness(),
        );
        Ok(Self {
            nodes,
            schema,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
            locations: Arc::new(OnceCell::new()),
            remaining: Arc::new(AtomicUsize::new(
                ways.output_partitioning().partition_count(),
            )),
            ways,
        })
    }
}

impl DisplayAs for WayNodesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "WayNodesExec: node locations by id")
    }
}

impl ExecutionPlan for WayNodesExec {
    fn name(&self) -> &str {
        "WayNodesExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.ways, &self.nodes]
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
        let [ways, nodes] = children.as_slice() else {
            return internal_err!("WayNodesExec expects two children");
        };
        Ok(Arc::new(WayNodesExec::try_new(
            ways.clone(),
            nodes.clone(),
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
        let (nodes, once) = (self.nodes.clone(), self.locations.clone());
        let remaining = self.remaining.clone();
        let ways = self.ways.clone();
        let schema = self.schema.clone();
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let stream = futures::stream::once(async move {
            let slot = once
                .get_or_try_init(|| async {
                    let locations = build_locations(nodes, ctx.clone()).await?;
                    Ok::<_, DataFusionError>(Mutex::new(Some(locations)))
                })
                .await?;
            let locations = slot.lock().unwrap().clone().ok_or_else(|| {
                internal_datafusion_err!("WayNodesExec: node array already freed")
            })?;
            let ways = ways.execute(partition, ctx)?;
            // The array goes back to the pool when the last partition's ways
            // end: the sorts after it get its memory.
            let state = (ways, Some(locations), once, remaining);
            Ok::<_, DataFusionError>(futures::stream::unfold(
                state,
                move |(mut ways, mut locations, once, remaining)| {
                    let (schema, metrics) = (schema.clone(), metrics.clone());
                    async move {
                        locations.as_ref()?;
                        let Some(batch) = ways.next().await else {
                            drop(locations.take());
                            if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                if let Some(slot) = once.get() {
                                    slot.lock().unwrap().take();
                                }
                            }
                            return None;
                        };
                        let found = locations.as_ref()?;
                        let timer = metrics.elapsed_compute().timer();
                        let out = batch.and_then(|b| look_up(&b, found, &schema));
                        timer.done();
                        if let Ok(out) = &out {
                            metrics.record_output(out.num_rows());
                        }
                        Some((out, (ways, locations, once, remaining)))
                    }
                },
            ))
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

/// Runs every partition of the node scan at once, each writing its nodes into
/// the array.
async fn build_locations(
    nodes: Arc<dyn ExecutionPlan>,
    ctx: Arc<TaskContext>,
) -> Result<Arc<Locations>> {
    let start = Instant::now();
    let locations = Arc::new(Locations::try_new(ctx.memory_pool())?);
    let tasks: Vec<_> = (0..nodes.output_partitioning().partition_count())
        .map(|partition| {
            let (nodes, ctx, locations) = (nodes.clone(), ctx.clone(), locations.clone());
            SpawnedTask::spawn(async move {
                let mut stream = nodes.execute(partition, ctx)?;
                let mut count = 0u64;
                while let Some(batch) = stream.next().await {
                    count += locations.insert(&batch?)?;
                }
                Ok::<_, DataFusionError>(count)
            })
        })
        .collect();
    let mut count = 0;
    for task in tasks {
        count += task
            .join_unwind()
            .await
            .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;
    }
    log::info!(
        "node locations: {count} nodes in {} chunks ({} MiB) in {:.1} s",
        locations.chunks_allocated(),
        locations.chunks_allocated() << (CHUNK_BITS + 3) >> 20,
        start.elapsed().as_secs_f64()
    );
    Ok(locations)
}

/// A batch of ways with each ref's coordinates; refs to missing nodes, and
/// ways left with none, are dropped.
fn look_up(batch: &RecordBatch, locations: &Locations, schema: &SchemaRef) -> Result<RecordBatch> {
    let ids = batch.column(WAY_ID).as_primitive::<Int64Type>();
    let refs = batch.column(WAY_REFS).as_list::<i32>();
    let mut kept = Vec::with_capacity(batch.num_rows());
    let mut ways = Vec::with_capacity(batch.num_rows());
    let mut out_refs = ListBuilder::new(Int64Builder::new());
    let mut lons = ListBuilder::new(Float64Builder::new());
    let mut lats = ListBuilder::new(Float64Builder::new());
    for (row, &id) in ids.values().iter().enumerate() {
        let way_refs = refs.value(row);
        let mut found = 0;
        for &node in way_refs.as_primitive::<Int64Type>().values() {
            if let Some((lon, lat)) = locations.get(node) {
                out_refs.values().append_value(node);
                lons.values().append_value(lon);
                lats.values().append_value(lat);
                found += 1;
            }
        }
        kept.push(found > 0);
        if found > 0 {
            ways.push(id);
            out_refs.append(true);
            lons.append(true);
            lats.append(true);
        }
    }
    let tags = filter(batch.column(WAY_TAGS), &BooleanArray::from(kept))?;
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ways)),
        Arc::new(out_refs.finish()),
        Arc::new(lons.finish()),
        Arc::new(lats.finish()),
        tags,
    ];
    Ok(RecordBatch::try_new(schema.clone(), columns)?)
}

/// Node coordinates by id, in 1e-7 degree units: latitude plus 2^30 in the
/// high half (never 0, as |lat| < 2^30 units), longitude in the low half, and
/// 0 where there's no node. The planet's coordinates are whole multiples of
/// 1e-7 degrees, so they come back as the same f64s the scan produced.
struct Locations {
    chunks: Vec<OnceLock<Box<[AtomicU64]>>>,
    /// The chunk table and every chunk allocated, from the memory pool.
    reservation: Mutex<MemoryReservation>,
}

impl fmt::Debug for Locations {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Locations({} chunks)", self.chunks_allocated())
    }
}

impl Locations {
    fn try_new(pool: &Arc<dyn MemoryPool>) -> Result<Self> {
        let chunks: Vec<_> = (0..MAX_NODE_ID >> CHUNK_BITS)
            .map(|_| OnceLock::new())
            .collect();
        let reservation = MemoryConsumer::new("WayNodesExec node locations").register(pool);
        reservation.try_grow(chunks.len() * size_of::<OnceLock<Box<[AtomicU64]>>>())?;
        Ok(Self {
            chunks,
            reservation: Mutex::new(reservation),
        })
    }

    /// Stores a batch of `(id, lat, lon)`, returning how many nodes it had.
    fn insert(&self, batch: &RecordBatch) -> Result<u64> {
        let ids = batch.column(NODE_ID).as_primitive::<Int64Type>().values();
        let lats = batch
            .column(NODE_LAT)
            .as_primitive::<Float64Type>()
            .values();
        let lons = batch
            .column(NODE_LON)
            .as_primitive::<Float64Type>()
            .values();
        let mut allocated = 0;
        for ((&id, &lat), &lon) in ids.iter().zip(lats.iter()).zip(lons.iter()) {
            let Some((chunk, slot)) = split(id) else {
                return internal_err!("node id {id} is outside 0..{MAX_NODE_ID}");
            };
            let units = |degrees: f64| (degrees * 1e7).round() as i64;
            let packed = (((units(lat) + (1 << 30)) as u64) << 32) | (units(lon) as u32 as u64);
            self.chunks[chunk].get_or_init(|| {
                allocated += 1;
                (0..1 << CHUNK_BITS).map(|_| AtomicU64::new(0)).collect()
            })[slot]
                .store(packed, Ordering::Relaxed);
        }
        // Accounted after the batch: at most a batch's chunks over the limit.
        if allocated > 0 {
            let bytes = (allocated * size_of::<AtomicU64>()) << CHUNK_BITS;
            self.reservation.lock().unwrap().try_grow(bytes)?;
        }
        Ok(ids.len() as u64)
    }

    /// `(lon, lat)` of a node, if the file has it.
    fn get(&self, id: i64) -> Option<(f64, f64)> {
        let (chunk, slot) = split(id)?;
        let packed = self.chunks[chunk].get()?[slot].load(Ordering::Relaxed);
        if packed == 0 {
            return None;
        }
        // The scan's own conversion: 1e-9 times whole nanodegrees.
        let degrees = |units: i64| 1e-9 * (units * 100) as f64;
        let lat = (packed >> 32) as i64 - (1 << 30);
        let lon = packed as u32 as i32 as i64;
        Some((degrees(lon), degrees(lat)))
    }

    fn chunks_allocated(&self) -> usize {
        self.chunks.iter().filter(|c| c.get().is_some()).count()
    }
}

/// A node id's chunk and slot, if it's in range.
fn split(id: i64) -> Option<(usize, usize)> {
    let id = u64::try_from(id).ok().filter(|&id| id < MAX_NODE_ID)?;
    Some((
        (id >> CHUNK_BITS) as usize,
        (id & ((1 << CHUNK_BITS) - 1)) as usize,
    ))
}
