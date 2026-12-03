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

//! Value-range router over unordered inputs, ported from Ballista's
//! `UnorderedRangeRepartitionExec`: reads N input partitions with no sort
//! assumption and sends each row to one of K outputs by its routing key, output
//! `p` owning `[cut[p-1], cut[p])`. Nothing comes out sorted; a `SortExec` on
//! each output sorts it.
//!
//! ```text
//!  rows → KeySketchExec → BufferExec (dam) → UnorderedRangeRepartitionExec (K) → SortExec, each output
//! ```
//!
//! The cuts come from the sketch ([`KeyStats::cuts_now`]) when the first batch
//! reaches a scatter task, which is when the dam below it has broken: the
//! sketch has seen as much of the input as memory held. Unsorted batches carry
//! keys from the whole range, so every output gets work from every input at
//! once, and the channels can be small and bounded: a scatter task waits only
//! while an output's sort is busy taking a batch.
use std::collections::VecDeque;
use std::fmt::{self, Formatter};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::arrow::compute::BatchCoalescer;
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_datafusion_err, internal_err, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalSortExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PhysicalExpr, PlanProperties, SendableRecordBatchStream,
};
use futures::StreamExt;
use tokio::sync::mpsc;

use crate::range_repartition::split_batch_by_range;
use crate::range_sketch::KeyStats;

/// Batches in flight per output: double buffering, one sent while the output's
/// sort takes another (`SEDONA_ROUTE_CHANNEL` overrides it, for experiments).
const CHANNEL_CAPACITY: usize = 2;

/// Bytes of whole batches one input may hold back for outputs whose sorts are
/// busy (spilling), before it waits for one of them (`SEDONA_ROUTE_BUFFER_MB`
/// overrides it). Reserved from the memory pool too: a refusal also waits.
const BUFFER_BYTES: usize = 512 << 20;

type Sender = mpsc::Sender<Result<RecordBatch>>;

pub struct UnorderedRangeRepartitionExec {
    input: Arc<dyn ExecutionPlan>,
    routing: PhysicalSortExpr,
    stats: Arc<KeyStats>,
    outputs: usize,
    state: Arc<Mutex<State>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

/// Set up by the first `execute`: one receiver per output (taken by its
/// `execute`), and the scatter tasks, aborted when this is dropped.
#[derive(Default)]
struct State {
    receivers: Vec<Option<mpsc::Receiver<Result<RecordBatch>>>>,
    tasks: Vec<SpawnedTask<()>>,
}

impl fmt::Debug for UnorderedRangeRepartitionExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "UnorderedRangeRepartitionExec({})", self.outputs)
    }
}

impl UnorderedRangeRepartitionExec {
    /// Routes `input` by `routing` (a `UInt64` the sketch in `stats` is of)
    /// into `outputs` partitions.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        routing: PhysicalSortExpr,
        stats: Arc<KeyStats>,
        outputs: usize,
    ) -> Result<Self> {
        if outputs == 0 {
            return internal_err!("UnorderedRangeRepartitionExec needs at least one output");
        }
        let properties = PlanProperties::new(
            EquivalenceProperties::new(input.schema()),
            Partitioning::UnknownPartitioning(outputs),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Ok(Self {
            input,
            routing,
            stats,
            outputs,
            state: Arc::new(Mutex::new(State::default())),
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Starts a scatter task per input partition, and makes the channels.
    fn start(&self, state: &mut State, ctx: &Arc<TaskContext>) {
        let capacity = std::env::var("SEDONA_ROUTE_CHANNEL")
            .ok()
            .and_then(|c| c.parse().ok())
            .unwrap_or(CHANNEL_CAPACITY);
        let (senders, receivers): (Vec<Sender>, Vec<_>) =
            (0..self.outputs).map(|_| mpsc::channel(capacity)).unzip();
        state.receivers = receivers.into_iter().map(Some).collect();
        let senders: Arc<[Sender]> = senders.into();
        for input in 0..self.input.output_partitioning().partition_count() {
            let send_time =
                MetricBuilder::new(&self.metrics).subset_time("scatter_send_time", input);
            let task = scatter(
                self.input.clone(),
                input,
                ctx.clone(),
                self.routing.clone(),
                self.stats.clone(),
                senders.clone(),
                send_time,
            );
            let senders = senders.clone();
            state.tasks.push(SpawnedTask::spawn(async move {
                if let Err(e) = task.await {
                    // Every output fails, rather than ending as if done.
                    let message = e.to_string();
                    for s in senders.iter() {
                        let _ = s
                            .send(Err(internal_datafusion_err!("scatter: {message}")))
                            .await;
                    }
                }
            }));
        }
    }
}

/// One input partition's rows, each to its output. An unsorted batch splits
/// into a sliver per output, so each output's slivers are gathered into whole
/// batches (the session's batch size) before they're sent: fewer, bigger sends,
/// and the sorts take batches of the usual size. Whole batches wait in an
/// [`Outbox`] while their output's sort is busy, so one sort pausing to spill
/// holds up only its own rows, not the input.
async fn scatter(
    input: Arc<dyn ExecutionPlan>,
    partition: usize,
    ctx: Arc<TaskContext>,
    routing: PhysicalSortExpr,
    stats: Arc<KeyStats>,
    senders: Arc<[Sender]>,
    send_time: datafusion::physical_plan::metrics::Time,
) -> Result<()> {
    let batch_size = ctx.session_config().batch_size();
    let cap = std::env::var("SEDONA_ROUTE_BUFFER_MB")
        .ok()
        .and_then(|mb| mb.parse::<usize>().ok())
        .map_or(BUFFER_BYTES, |mb| mb << 20);
    let reservation = MemoryConsumer::new(format!("UnorderedRangeRepartitionExec[{partition}]"))
        .with_can_spill(true)
        .register(ctx.memory_pool());
    let mut outbox = Outbox::new(&senders, reservation, cap, send_time);
    let mut stream = input.execute(partition, ctx)?;
    let mut pending: Vec<BatchCoalescer> = (0..senders.len())
        .map(|_| BatchCoalescer::new(input.schema(), batch_size))
        .collect();
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        let cuts = stats.cuts_now(senders.len()).await;
        let splits = split_batch_by_range(&batch, &routing.expr, &cuts, routing.options)?;
        for (output, part) in splits.into_iter().enumerate() {
            if part.num_rows() == 0 {
                continue;
            }
            pending[output].push_batch(part)?;
            while let Some(whole) = pending[output].next_completed_batch() {
                outbox.push(output, whole);
            }
        }
        outbox.send_ready();
        outbox.wait_while_full().await;
        if senders.iter().all(|s| s.is_closed()) {
            return Ok(());
        }
    }
    for (output, rest) in pending.iter_mut().enumerate() {
        rest.finish_buffered_batch()?;
        while let Some(whole) = rest.next_completed_batch() {
            outbox.push(output, whole);
        }
    }
    outbox.drain().await;
    Ok(())
}

/// One input's whole batches not yet taken by their outputs, a queue per output,
/// their bytes held in a reservation. Sends go to whichever outputs have room;
/// the input waits only when the queues are over the cap (or the pool refuses
/// them), and then only until any one output takes a batch.
struct Outbox<'a> {
    senders: &'a [Sender],
    queues: Vec<VecDeque<RecordBatch>>,
    reservation: MemoryReservation,
    bytes: usize,
    cap: usize,
    refused: bool,
    send_time: datafusion::physical_plan::metrics::Time,
}

impl<'a> Outbox<'a> {
    fn new(
        senders: &'a [Sender],
        reservation: MemoryReservation,
        cap: usize,
        send_time: datafusion::physical_plan::metrics::Time,
    ) -> Self {
        Self {
            senders,
            queues: (0..senders.len()).map(|_| VecDeque::new()).collect(),
            reservation,
            bytes: 0,
            cap,
            refused: false,
            send_time,
        }
    }

    fn push(&mut self, output: usize, batch: RecordBatch) {
        if self.senders[output].is_closed() {
            // A closed output (its consumer gone) just stops getting rows.
            return;
        }
        let size = batch.get_array_memory_size();
        if self.reservation.try_grow(size).is_err() {
            // Held anyway, unreserved; the input waits until it's under again.
            self.refused = true;
        }
        self.bytes += size;
        self.queues[output].push_back(batch);
    }

    /// Sends every queued batch whose output has room, without waiting.
    fn send_ready(&mut self) {
        for output in 0..self.senders.len() {
            while !self.queues[output].is_empty() {
                match self.senders[output].try_reserve() {
                    Ok(permit) => {
                        let batch = self.queues[output].pop_front().unwrap();
                        self.release(batch.get_array_memory_size());
                        permit.send(Ok(batch));
                    }
                    Err(mpsc::error::TrySendError::Full(())) => break,
                    Err(mpsc::error::TrySendError::Closed(())) => self.discard(output),
                }
            }
        }
    }

    /// While over the cap: waits for any output with queued batches to have
    /// room, sends to it, then to every other output that has room.
    async fn wait_while_full(&mut self) {
        while self.bytes > self.cap || self.refused {
            if !self.send_one().await {
                return;
            }
            self.send_ready();
        }
    }

    /// Everything queued, at the end of the input.
    async fn drain(&mut self) {
        while self.send_one().await {
            self.send_ready();
        }
    }

    /// Waits for whichever output with queued batches takes one first, and
    /// sends it; false when nothing is queued.
    async fn send_one(&mut self) -> bool {
        let waiting: Vec<usize> = (0..self.queues.len())
            .filter(|&o| !self.queues[o].is_empty())
            .collect();
        if waiting.is_empty() {
            return false;
        }
        // Neither the timer nor a permit may hold `self` borrowed.
        let send_time = self.send_time.clone();
        let _timer = send_time.timer();
        let senders = self.senders;
        let reserves = waiting.iter().map(|&o| Box::pin(senders[o].reserve()));
        let (permit, index, _) = futures::future::select_all(reserves).await;
        let output = waiting[index];
        match permit {
            Ok(permit) => {
                let batch = self.queues[output].pop_front().unwrap();
                self.release(batch.get_array_memory_size());
                permit.send(Ok(batch));
            }
            Err(_) => self.discard(output),
        }
        true
    }

    fn discard(&mut self, output: usize) {
        for batch in std::mem::take(&mut self.queues[output]) {
            self.release(batch.get_array_memory_size());
        }
    }

    fn release(&mut self, size: usize) {
        self.bytes -= size;
        self.reservation.shrink(size.min(self.reservation.size()));
        // After a refusal, catch the reservation up to what's held once the pool
        // has room again.
        if self.refused
            && self
                .reservation
                .try_grow(self.bytes - self.reservation.size())
                .is_ok()
        {
            self.refused = false;
        }
    }
}

impl DisplayAs for UnorderedRangeRepartitionExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "UnorderedRangeRepartitionExec: routing={} → {} unsorted partitions, cuts sketched",
            self.routing, self.outputs
        )
    }
}

impl ExecutionPlan for UnorderedRangeRepartitionExec {
    fn name(&self) -> &str {
        "UnorderedRangeRepartitionExec"
    }

    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        f(&self.routing.expr)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("UnorderedRangeRepartitionExec expects exactly one child");
        };
        Ok(Arc::new(Self::try_new(
            input.clone(),
            self.routing.clone(),
            self.stats.clone(),
            self.outputs,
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
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal_datafusion_err!("router state mutex poisoned"))?;
        if state.receivers.is_empty() {
            self.start(&mut state, &ctx);
        }
        let Some(slot) = state.receivers.get_mut(partition) else {
            return internal_err!("UnorderedRangeRepartitionExec has no partition {partition}");
        };
        let Some(receiver) = slot.take() else {
            return internal_err!("UnorderedRangeRepartitionExec partition {partition} run twice");
        };
        drop(state);
        let metrics = BaselineMetrics::new(&self.metrics, partition);
        let stream = futures::stream::unfold(receiver, |mut r| async move {
            r.recv().await.map(|batch| (batch, r))
        })
        .inspect(move |batch| {
            if let Ok(batch) = batch {
                metrics.record_output(batch.num_rows());
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}
