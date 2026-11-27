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

//! Value-range router over N locally-sorted input partitions, ported from
//! Ballista's `OrderedRangeRepartitionExec`. Redistributes them into K
//! range-disjoint output partitions where each output is fully sorted on the
//! routing expression; concatenating the K outputs in order yields a
//! globally-sorted stream.
//!
//! ```text
//!    N sorted input                                     outputs (K = 4, each sorted)
//!    partitions
//!         ─┐                                            ┌─▶ 0: sorted, key < c₁
//!         ─┼──▶ OrderedRangeRepartitionExec (K = 4) ─────┼─▶ 1: sorted, c₁ ≤ key < c₂
//!         ─┤                                            ├─▶ 2: sorted, c₂ ≤ key < c₃
//!         ─┘                                            └─▶ 3: sorted, c₃ ≤ key
//!
//!    Inside: N × K channels + K k-way merges. Each of N scatter tasks splits
//!    its sorted input by the K-1 cuts and forwards each sub-batch to its
//!    output's sender. Each of K outputs runs a `StreamingMerge` across the N
//!    sub-streams targeting it, so the output stream is sorted.
//! ```
//!
//! The cuts are either given to the constructor, where the data's layout
//! already fixes them (an OSM file's node partitions are id ranges), or, as in
//! Ballista, discovered at runtime from a sketch of the routing key
//! ([`crate::range_sketch`]): each scatter task takes its first sorted batch,
//! which means its own partition's input has gone by the sketch, then waits for
//! the others and routes by the merged sketch's quantiles.
//!
//! The channels are bounded by default: a scatter task waits for a slow
//! output. That suits inputs that are disjoint in the routing key (id ranges),
//! where each input feeds one or two outputs. Where every input spans the
//! whole key range, as after sorting rows from all over the world by cell, the
//! N sorted inputs all start at the lowest keys: with bounded channels they
//! advance in step, so only the output owning the current keys has work, and
//! the outputs run one after another. [`with_spilled_channels`] makes each
//! channel a spill file read as it's written instead
//! (DataFusion's `spill_pool`): inputs never wait, and every output merges at
//! once.
//!
//! [`with_spilled_channels`]: OrderedRangeRepartitionExec::with_spilled_channels
use std::fmt::{self, Debug, Formatter};
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};

use arrow_array::{RecordBatch, UInt32Array};
use arrow_schema::{SchemaRef, SortOptions};
use datafusion::arrow::compute::take_arrays;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_datafusion_err, internal_err, Result, ScalarValue};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, OrderingRequirements, Partitioning,
    PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{
    apply_expression_roots, CardinalityEffect, EvaluationType, SchedulingType,
};
use datafusion::physical_plan::metrics::SpillMetrics;
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time,
};
use datafusion::physical_plan::sorts::streaming_merge::StreamingMergeBuilder;
use datafusion::physical_plan::spill::spill_pool::{self, SpillPoolSink};
use datafusion::physical_plan::spill::SpillManager;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use futures::{FutureExt, StreamExt};

use crate::range_sketch::KeyStats;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// Per-output-partition channel capacity, per input source. Total buffered
/// batches at rest ≤ `N × K × CHANNEL_CAPACITY`.
const CHANNEL_CAPACITY: usize = 2;

/// Value-range router that preserves the input's sort order. See the
/// module-level docs.
pub struct OrderedRangeRepartitionExec {
    input: Arc<dyn ExecutionPlan>,
    /// Lexicographic ORDER BY; the first entry routes.
    order_by: Vec<PhysicalSortExpr>,
    /// The K-1 boundaries, in the routing expression's sort order. Output `p`
    /// holds keys in `[cuts[p-1], cuts[p])`, half-open.
    cuts: Cuts,
    /// Channels are spill files rather than bounded queues
    /// ([`Self::with_spilled_channels`]).
    spilled: bool,
    /// Lazy channel + merge-stream setup guarded by `Mutex`. The first
    /// `execute()` call spawns the N input-reader tasks, wires N × K channels,
    /// and constructs K `StreamingMerge` streams, one per output partition.
    /// Subsequent `execute(p)` calls take `merged_streams[p]`.
    state: Arc<Mutex<DispatchState>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

/// Where the cuts come from.
#[derive(Debug, Clone)]
enum Cuts {
    Fixed(Arc<[ScalarValue]>),
    /// From a sketch of the routing key, for `outputs` outputs.
    Sketched {
        stats: Arc<KeyStats>,
        outputs: usize,
    },
}

impl Cuts {
    fn outputs(&self) -> usize {
        match self {
            Cuts::Fixed(cuts) => cuts.len() + 1,
            Cuts::Sketched { outputs, .. } => *outputs,
        }
    }

    /// The cuts; for sketched ones, once every input partition has drained.
    async fn resolve(&self) -> Arc<[ScalarValue]> {
        match self {
            Cuts::Fixed(cuts) => cuts.clone(),
            Cuts::Sketched { stats, outputs } => stats.cuts(*outputs).await,
        }
    }
}

/// Per-exec-instance lazy state.
struct DispatchState {
    /// K slots. Each holds `Some(stream)` after setup, `None` once its output
    /// partition has been consumed.
    merged_streams: Vec<Option<SendableRecordBatchStream>>,
    initialized: bool,
}

impl OrderedRangeRepartitionExec {
    /// `order_by` must be non-empty and a prefix of `input.output_ordering()`;
    /// `cuts` must be sorted in the routing expression's order.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        order_by: Vec<PhysicalSortExpr>,
        cuts: Vec<ScalarValue>,
    ) -> Result<Self> {
        Self::with_cuts(input, order_by, Cuts::Fixed(cuts.into()))
    }

    /// `outputs` partitions, cut at equal shares of the rows by `stats`, a
    /// [`crate::range_sketch::KeySketchExec`]'s sketch of the routing key
    /// below the sort that feeds `input`.
    pub fn try_new_sketched(
        input: Arc<dyn ExecutionPlan>,
        order_by: Vec<PhysicalSortExpr>,
        stats: Arc<KeyStats>,
        outputs: usize,
    ) -> Result<Self> {
        Self::with_cuts(input, order_by, Cuts::Sketched { stats, outputs })
    }

    fn with_cuts(
        input: Arc<dyn ExecutionPlan>,
        order_by: Vec<PhysicalSortExpr>,
        cuts: Cuts,
    ) -> Result<Self> {
        if order_by.is_empty() {
            return internal_err!(
                "OrderedRangeRepartitionExec requires at least one ORDER BY expression"
            );
        }
        let schema = input.schema();
        let lex_ordering = LexOrdering::new(order_by.clone()).ok_or_else(|| {
            internal_datafusion_err!("order_by is non-empty but LexOrdering rejected it")
        })?;
        let Some(input_ordering) = input.output_ordering() else {
            return internal_err!(
                "OrderedRangeRepartitionExec requires sorted input — child plan claims no ordering"
            );
        };
        if !input_ordering.starts_with(&lex_ordering) {
            return internal_err!(
                "OrderedRangeRepartitionExec: ORDER BY [{lex_ordering}] is not a prefix of \
                 the child's declared ordering [{input_ordering}]"
            );
        }
        let eq_properties = EquivalenceProperties::new_with_orderings(schema, vec![lex_ordering]);
        let properties = Arc::new(
            PlanProperties::new(
                eq_properties,
                Partitioning::UnknownPartitioning(cuts.outputs()),
                input.pipeline_behavior(),
                input.boundedness(),
            )
            // Scatter tasks eagerly drive their inputs the moment `execute()`
            // is first called, and their per-output channels are the yield
            // points — same combination DataFusion's RepartitionExec uses.
            .with_evaluation_type(EvaluationType::Eager)
            .with_scheduling_type(SchedulingType::Cooperative),
        );
        let state = Arc::new(Mutex::new(DispatchState {
            merged_streams: Vec::new(),
            initialized: false,
        }));
        Ok(Self {
            input,
            order_by,
            cuts,
            spilled: false,
            state,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Sends each output's sub-batches through a spill file, read as it's
    /// written, instead of a bounded channel: a scatter task never waits for
    /// an output, so outputs don't take turns when every input spans every
    /// range. Costs a write and a read of everything routed (usually from the
    /// page cache). Spills like a sort, with the session's spill compression.
    pub fn with_spilled_channels(mut self) -> Self {
        self.spilled = true;
        self
    }

    /// K — the output partition count.
    pub fn output_partitions(&self) -> usize {
        self.cuts.outputs()
    }
}

impl Debug for OrderedRangeRepartitionExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("OrderedRangeRepartitionExec")
            .field("order_by", &self.order_by)
            .field("cuts", &self.cuts)
            .finish()
    }
}

impl DisplayAs for OrderedRangeRepartitionExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        let routing = &self.order_by[0];
        write!(
            f,
            "OrderedRangeRepartitionExec: routing={} {} → {} sorted partitions{}{}",
            routing.expr,
            if routing.options.descending {
                "desc"
            } else {
                "asc"
            },
            self.output_partitions(),
            match self.cuts {
                Cuts::Fixed(_) => "",
                Cuts::Sketched { .. } => ", cuts sketched",
            },
            if self.spilled {
                ", spilled channels"
            } else {
                ""
            }
        )
    }
}

impl ExecutionPlan for OrderedRangeRepartitionExec {
    fn name(&self) -> &str {
        "OrderedRangeRepartitionExec"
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

    /// The ORDER BY expressions are evaluated on the scatter side to route rows
    /// by value range, and again by the per-output `StreamingMerge`.
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(self.order_by.iter().map(|sort_expr| &sort_expr.expr), f)
    }

    /// Input distribution is irrelevant — every row is re-routed by value range.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::UnspecifiedDistribution]
    }

    /// The child MUST be sorted on `order_by`: each output's `StreamingMerge`
    /// assumes its N sub-streams are locally sorted.
    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        let Some(lex) = LexOrdering::new(self.order_by.clone()) else {
            return vec![None];
        };
        vec![Some(OrderingRequirements::new(lex.into()))]
    }

    /// Each output is a k-way merge of sorted sub-streams, so order is kept.
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    /// All N input partitions are already read concurrently and scattered.
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    /// Every input row is emitted exactly once.
    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!(
                "OrderedRangeRepartitionExec expects exactly one child, got {}",
                children.len()
            );
        };
        let mut exec = OrderedRangeRepartitionExec::with_cuts(
            input.clone(),
            self.order_by.clone(),
            self.cuts.clone(),
        )?;
        exec.spilled = self.spilled;
        Ok(Arc::new(exec))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal_datafusion_err!("dispatch state mutex poisoned"))?;
        if !state.initialized {
            self.initialize_state(&mut state, &ctx)?;
        }
        let Some(slot) = state.merged_streams.get_mut(partition) else {
            return internal_err!(
                "OrderedRangeRepartitionExec: partition {} out of range (have {})",
                partition,
                self.output_partitions()
            );
        };
        slot.take().ok_or_else(|| {
            internal_datafusion_err!(
                "OrderedRangeRepartitionExec: execute({partition}) called twice \
                 on the same instance"
            )
        })
    }
}

impl OrderedRangeRepartitionExec {
    /// First-execute() setup: create N × K channels, spawn N scatter tasks,
    /// build K `StreamingMerge` streams. Called once, under the state `Mutex`.
    fn initialize_state(&self, state: &mut DispatchState, ctx: &Arc<TaskContext>) -> Result<()> {
        let input_partitions = self.input.output_partitioning().partition_count();
        let output_partitions = self.output_partitions();
        let schema = self.schema();
        let lex_ordering = LexOrdering::new(self.order_by.clone()).ok_or_else(|| {
            internal_datafusion_err!("order_by is non-empty but LexOrdering rejected it")
        })?;

        // Two layouts of the same channels:
        //   • senders_per_input[i][p]: scatter task i's handle to output p.
        //   • receivers_per_output[p]: N sub-streams feeding output p's merge.
        let mut senders_per_input: Vec<Vec<Sink>> = Vec::with_capacity(input_partitions);
        let mut receivers_per_output: Vec<Vec<SendableRecordBatchStream>> = (0..output_partitions)
            .map(|_| Vec::with_capacity(input_partitions))
            .collect();
        // Spilled: one spill manager per output, so each output's spills show
        // in its own partition's metrics.
        let spill_managers: Vec<Arc<SpillManager>> = if self.spilled {
            (0..output_partitions)
                .map(|output| {
                    Arc::new(
                        SpillManager::new(
                            ctx.runtime_env(),
                            SpillMetrics::new(&self.metrics, output),
                            schema.clone(),
                        )
                        .with_compression_type(ctx.session_config().spill_compression()),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let max_file_size = ctx
            .session_config()
            .options()
            .execution
            .max_spill_file_size_bytes
            .get();
        for _ in 0..input_partitions {
            let mut senders = Vec::with_capacity(output_partitions);
            for (output, per_output_receivers) in receivers_per_output.iter_mut().enumerate() {
                let (tx, rx) = mpsc::channel(CHANNEL_CAPACITY);
                let errors = Box::pin(RecordBatchStreamAdapter::new(
                    schema.clone(),
                    ReceiverStream::new(rx),
                )) as SendableRecordBatchStream;
                if self.spilled {
                    // The file, then whatever error the scatter ended with.
                    let (file, reader) =
                        spill_pool::spsc_channel(max_file_size, spill_managers[output].clone());
                    senders.push(Sink::Spill {
                        file: Arc::new(file),
                        errors: tx,
                    });
                    per_output_receivers.push(Box::pin(RecordBatchStreamAdapter::new(
                        schema.clone(),
                        reader.chain(errors),
                    )));
                } else {
                    senders.push(Sink::Channel(tx));
                    per_output_receivers.push(errors);
                }
            }
            senders_per_input.push(senders);
        }

        let cuts = self.cuts.clone();
        // `SpawnedTask` aborts its tokio task on drop. The output streams hold
        // the tasks, not this exec: a caller may drop the plan once it has its
        // streams (`execute_stream_partitioned` does), and the scatter has to
        // keep running for as long as anyone reads. Ballista's executor keeps
        // plans alive, so there the exec could hold them.
        let mut drop_helper = Vec::with_capacity(input_partitions);
        for (input_partition, senders) in senders_per_input.into_iter().enumerate() {
            let outputs: Outputs = Arc::new(Mutex::new(senders.into_iter().map(Some).collect()));
            let metrics = ScatterMetrics::new(&self.metrics, input_partition);
            drop_helper.push(SpawnedTask::spawn(guarded_scatter(
                scatter_input_partition(
                    self.input.clone(),
                    input_partition,
                    ctx.clone(),
                    self.order_by[0].clone(),
                    outputs.clone(),
                    cuts.clone(),
                    metrics,
                ),
                outputs,
            )));
        }
        let scatter_tasks = Arc::new(drop_helper);

        // One `StreamingMerge` per output partition, merging the N
        // sub-streams that target it, in sort order.
        let mut merged_streams = Vec::with_capacity(output_partitions);
        for (output_partition, sub_streams) in receivers_per_output.into_iter().enumerate() {
            let merged = StreamingMergeBuilder::new()
                .with_streams(sub_streams)
                .with_schema(schema.clone())
                .with_expressions(&lex_ordering)
                .with_batch_size(ctx.session_config().batch_size())
                .with_metrics(BaselineMetrics::new(&self.metrics, output_partition))
                .with_reservation(
                    datafusion::execution::memory_pool::MemoryConsumer::new(format!(
                        "OrderedRangeRepartitionExec[out={output_partition}]"
                    ))
                    .register(ctx.memory_pool()),
                )
                .build()?;
            let scatter_tasks = scatter_tasks.clone();
            let merged = merged.map(move |batch| {
                let _alive = &scatter_tasks;
                batch
            });
            merged_streams.push(Some(
                Box::pin(RecordBatchStreamAdapter::new(schema.clone(), merged))
                    as SendableRecordBatchStream,
            ));
        }
        state.merged_streams = merged_streams;
        state.initialized = true;
        Ok(())
    }
}

/// Per-input-partition scatter counters. Merge-side metrics (per output
/// partition) are recorded by `StreamingMerge` via `BaselineMetrics`.
struct ScatterMetrics {
    /// Total scatter compute, excluding time spent waiting on the child.
    elapsed_compute: Time,
    /// `split_batch_by_range` cost alone.
    split_time: Time,
    /// Sending sub-batches, including backpressure waits: high values mean
    /// the downstream merges are slow to drain.
    send_time: Time,
    input_rows: Count,
    /// Sub-batches sent; under skew much larger than the input batches.
    scattered_batches: Count,
}

impl ScatterMetrics {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            elapsed_compute: MetricBuilder::new(metrics)
                .subset_time("scatter_elapsed_compute", partition),
            split_time: MetricBuilder::new(metrics).subset_time("scatter_split_time", partition),
            send_time: MetricBuilder::new(metrics).subset_time("scatter_send_time", partition),
            input_rows: MetricBuilder::new(metrics).counter("scatter_input_rows", partition),
            scattered_batches: MetricBuilder::new(metrics)
                .counter("scatter_output_sub_batches", partition),
        }
    }
}

/// A scatter task's way to one output.
#[derive(Clone)]
enum Sink {
    /// A bounded channel: a full one suspends the scatter (backpressure).
    Channel(mpsc::Sender<Result<RecordBatch>>),
    /// A spill file the output reads as it's written, which never blocks, and
    /// a channel after it for the scatter's error, if it ends with one.
    Spill {
        file: Arc<SpillPoolSink>,
        errors: mpsc::Sender<Result<RecordBatch>>,
    },
}

impl Sink {
    async fn send(&self, batch: RecordBatch) -> Result<()> {
        match self {
            // A send error means that output's reader is gone.
            Sink::Channel(tx) => {
                let _ = tx.send(Ok(batch)).await;
                Ok(())
            }
            Sink::Spill { file, .. } => file.push_batch(&batch),
        }
    }

    async fn send_error(&self, err: datafusion::error::DataFusionError) {
        let (Sink::Channel(tx) | Sink::Spill { errors: tx, .. }) = self;
        let _ = tx.send(Err(err)).await;
    }

    /// The output's reader is gone.
    fn is_closed(&self) -> bool {
        let (Sink::Channel(tx) | Sink::Spill { errors: tx, .. }) = self;
        tx.is_closed()
    }
}

/// One scatter task's senders, one slot per output. `None` once that output is
/// closed.
type Slots = Vec<Option<Sink>>;

/// [`Slots`] shared between the scatter and its guard, so that an error or
/// panic can still reach every output the scatter hadn't closed.
type Outputs = Arc<Mutex<Slots>>;

/// One background task per input partition: reads the sorted input and
/// dispatches each batch via `split_batch_by_range` to the K outputs.
///
/// Because the input is sorted, once a batch reaches output `q`, no later row
/// can belong to an output below `q`, so those are closed right away. Each
/// output's merge needs a batch or an EOF from every input before it can emit,
/// and with bounded channels, an input that skipped a range would otherwise
/// only send that EOF at its very end, after blocking on fuller channels
/// further up: a deadlock.
///
/// TODO (as in Ballista): input is sorted, so binary-searching each batch's
/// head/tail against the cuts and sending zero-copy slices would replace the
/// per-row routing and `take`.
async fn scatter_input_partition(
    child: Arc<dyn ExecutionPlan>,
    input_partition: usize,
    ctx: Arc<TaskContext>,
    routing_sort: PhysicalSortExpr,
    outputs: Outputs,
    cuts: Cuts,
    metrics: ScatterMetrics,
) -> Result<()> {
    let mut stream = child.execute(input_partition, ctx)?;
    // Sketched cuts are known once every partition's input has gone by the
    // sketch; this partition's has once its first sorted batch is out.
    let Some(first) = stream.next().await else {
        return Ok(());
    };
    let mut first = Some(first?);
    let cuts = cuts.resolve().await;
    loop {
        let batch_result = match first.take() {
            Some(batch) => Ok(batch),
            None => match stream.next().await {
                Some(batch) => batch,
                None => break,
            },
        };
        // Every downstream merger dropped its receiver, or every output is
        // closed — no one's listening.
        if lock(&outputs)?.iter().flatten().all(|s| s.is_closed()) {
            return Ok(());
        }
        let compute_timer = metrics.elapsed_compute.timer();
        let batch = batch_result?;
        metrics.input_rows.add(batch.num_rows());
        let split_timer = metrics.split_time.timer();
        let splits = split_batch_by_range(&batch, &routing_sort.expr, &cuts, routing_sort.options)?;
        split_timer.done();
        compute_timer.done();
        for (output, sub) in splits.into_iter().enumerate() {
            if sub.num_rows() == 0 {
                continue;
            }
            // Everything below this output is behind us: close it.
            let sender = {
                let mut outputs = lock(&outputs)?;
                for passed in outputs.iter_mut().take(output) {
                    passed.take();
                }
                outputs[output].clone()
            };
            let Some(sender) = sender else {
                return internal_err!(
                    "OrderedRangeRepartitionExec: input partition {input_partition} is not \
                     sorted, a row went back to the closed output {output}"
                );
            };
            let send_timer = metrics.send_time.timer();
            // A full channel suspends this task, and so the input read:
            // backpressure. A spill file takes the batch at disk speed.
            sender.send(sub).await?;
            send_timer.done();
            metrics.scattered_batches.add(1);
        }
    }
    Ok(())
}

fn lock(outputs: &Outputs) -> Result<std::sync::MutexGuard<'_, Slots>> {
    outputs
        .lock()
        .map_err(|_| internal_datafusion_err!("scatter outputs mutex poisoned"))
}

/// Split `batch` along boundaries under the half-open convention. Empty buckets
/// produce empty `RecordBatch`es rather than being omitted, so callers can index
/// by partition id. Boundaries must be in `options` order.
pub(crate) fn split_batch_by_range(
    batch: &RecordBatch,
    routing_expr: &Arc<dyn PhysicalExpr>,
    boundaries: &[ScalarValue],
    options: SortOptions,
) -> Result<Vec<RecordBatch>> {
    let output_partitions = boundaries.len() + 1;
    let schema = batch.schema();
    if batch.num_rows() == 0 {
        return Ok((0..output_partitions)
            .map(|_| RecordBatch::new_empty(schema.clone()))
            .collect());
    }
    let [first_boundary, ..] = boundaries else {
        return Ok(vec![batch.clone()]);
    };
    let keys = routing_expr.evaluate(batch)?;
    let keys = keys.into_array(batch.num_rows())?;

    let converter = RowConverter::new(vec![SortField::new_with_options(
        keys.data_type().clone(),
        options,
    )])
    .map_err(|e| {
        internal_datafusion_err!(
            "range-repartition: {:?} has no row encoding: {e}",
            keys.data_type()
        )
    })?;
    let boundaries =
        converter.convert_columns(&[ScalarValue::iter_to_array(boundaries.iter().cloned())
            .map_err(|e| {
                internal_datafusion_err!(
                    "range-repartition: boundaries starting {first_boundary:?} do not form \
             one array: {e}"
                )
            })?])?;
    let boundaries: Vec<_> = boundaries.iter().collect();
    let keys = converter.convert_columns(&[keys])?;

    let mut buckets: Vec<Vec<u32>> = (0..output_partitions).map(|_| Vec::new()).collect();
    for (row_idx, key) in keys.iter().enumerate() {
        let bucket_idx = boundaries.partition_point(|boundary| *boundary <= key);
        buckets[bucket_idx].push(row_idx as u32);
    }

    let mut result = Vec::with_capacity(output_partitions);
    for row_idxs in buckets {
        if row_idxs.is_empty() {
            result.push(RecordBatch::new_empty(schema.clone()));
        } else {
            let row_idxs = UInt32Array::from(row_idxs);
            let bucketed = take_arrays(batch.columns(), &row_idxs, None)?;
            result.push(RecordBatch::try_new(schema.clone(), bucketed)?);
        }
    }
    Ok(result)
}

/// Best-effort broadcast of a terminal error to every output channel.
/// `DataFusionError` isn't `Clone`; serialize via `to_string` and re-wrap as
/// `Internal` on replicas beyond the first.
async fn broadcast_error(senders: &[Sink], err: datafusion::error::DataFusionError) {
    let message = err.to_string();
    let mut first = Some(err);
    for sender in senders.iter() {
        let err = match first.take() {
            Some(original) => original,
            None => internal_datafusion_err!("{}", message),
        };
        sender.send_error(err).await;
    }
}

/// Run a scatter body and convert every terminal state — clean EOF, error, or
/// panic — into an explicit signal on the K output channels, so a panic
/// becomes a broadcast error rather than a silent sender drop that downstream
/// would misread as a clean EOF.
///
/// Outputs the scatter already closed got their EOF then and are not told.
///
/// `AssertUnwindSafe` is safe here because the scatter futures' captured state
/// is `Arc`s and owned locals — nothing observes post-panic state.
async fn guarded_scatter<F>(fut: F, outputs: Outputs)
where
    F: Future<Output = Result<()>>,
{
    let result = AssertUnwindSafe(fut).catch_unwind().await;
    // A panic while the lock was held poisons it; the senders are still fine.
    let senders: Vec<_> = match outputs.lock() {
        Ok(mut outputs) => outputs.drain(..).flatten().collect(),
        Err(poisoned) => poisoned.into_inner().drain(..).flatten().collect(),
    };
    match result {
        Ok(Ok(())) => {
            // Drop the senders — receivers see clean EOF.
        }
        Ok(Err(err)) => broadcast_error(&senders, err).await,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&'static str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic payload".to_string()
            };
            broadcast_error(
                &senders,
                internal_datafusion_err!("scatter task panicked: {msg}"),
            )
            .await;
        }
    }
}
