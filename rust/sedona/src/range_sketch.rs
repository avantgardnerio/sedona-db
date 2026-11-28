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

//! `KeySketchExec`: a passthrough that sketches a `UInt64` key, for range
//! cuts that follow the data rather than the key's domain. As Ballista's
//! `RuntimeStatsExec`, but in-process and for one integer key, so the sketch
//! is a plain [`KllSketch<u64>`].
//!
//! Each partition's stream sketches into its own slot of the shared
//! [`KeyStats`], and counts itself drained when it ends (or is dropped).
//! [`KeyStats::cuts`] waits until every partition has drained, merges the
//! sketches, and returns the keys at equal shares of the rows;
//! [`KeyStats::cuts_now`] merges what the sketches have seen so far.
//!
//! ```text
//! rows → KeySketchExec → SortExec → OrderedRangeRepartitionExec (cuts)
//! rows → KeySketchExec → BufferExec (dam) → UnorderedRangeRepartitionExec (cuts_now) → SortExec
//! ```
//!
//! In the first, the `SortExec` is the dam: it emits nothing until its whole
//! input has gone by the sketch, so by the time a scatter task has a sorted
//! batch, its own partition has drained, and it waits only for the others. In
//! the second, the `BufferExec` holds rows until memory runs short, and the
//! cuts come from what had gone by the sketch by then.
use std::fmt::{self, Formatter};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::RecordBatch;
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, Result, ScalarValue};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PhysicalExpr,
    PlanProperties, RecordBatchStream, SendableRecordBatchStream,
};
use futures::{Stream, StreamExt};
use tokio::sync::{watch, OnceCell};

use crate::kll::KllSketch;

/// KLL capacity: Ballista's choice, worst-case rank error ~0.2% at 1M rows.
const KLL_K: usize = 800;

/// Every partition's sketch, and the cuts from them.
#[derive(Debug)]
pub struct KeyStats {
    sketches: Vec<Mutex<KllSketch<u64>>>,
    /// Partitions not yet drained.
    remaining: watch::Sender<usize>,
    cuts: OnceCell<Arc<[ScalarValue]>>,
}

impl KeyStats {
    pub fn new(partitions: usize) -> Arc<Self> {
        Arc::new(Self {
            sketches: (0..partitions)
                .map(|_| Mutex::new(KllSketch::new(KLL_K)))
                .collect(),
            remaining: watch::Sender::new(partitions),
            cuts: OnceCell::new(),
        })
    }

    fn drained(&self) {
        self.remaining.send_modify(|r| *r = r.saturating_sub(1));
    }

    /// The `outputs - 1` keys splitting the rows into `outputs` equal shares,
    /// non-decreasing (a key heavier than a share repeats, leaving outputs
    /// empty), once every partition has drained. Computed once.
    pub async fn cuts(&self, outputs: usize) -> Arc<[ScalarValue]> {
        self.cuts
            .get_or_init(|| async {
                let mut remaining = self.remaining.subscribe();
                let _ = remaining.wait_for(|&r| r == 0).await;
                self.merged_cuts(outputs)
            })
            .await
            .clone()
    }

    /// As [`Self::cuts`], but from what the sketches have seen so far, without
    /// waiting for any partition to drain. Computed once.
    pub async fn cuts_now(&self, outputs: usize) -> Arc<[ScalarValue]> {
        self.cuts
            .get_or_init(|| async { self.merged_cuts(outputs) })
            .await
            .clone()
    }

    fn merged_cuts(&self, outputs: usize) -> Arc<[ScalarValue]> {
        let mut all = KllSketch::new(KLL_K);
        for sketch in &self.sketches {
            all.merge(sketch.lock().unwrap().clone());
        }
        let rows = all.count();
        let ranks: Vec<u64> = (1..outputs as u64)
            .map(|i| rows * i / outputs as u64)
            .collect();
        let cuts: Arc<[ScalarValue]> = all
            .at_ranks(&ranks)
            .into_iter()
            .map(|key| ScalarValue::UInt64(Some(key.copied().unwrap_or(0))))
            .collect();
        log::info!("sketched cuts for {outputs} outputs over {rows} rows: {cuts:?}");
        cuts
    }
}

#[derive(Debug)]
pub struct KeySketchExec {
    input: Arc<dyn ExecutionPlan>,
    column: usize,
    stats: Arc<KeyStats>,
}

impl KeySketchExec {
    /// Sketches `input`'s `column` (a `UInt64`) into `stats`, which must be
    /// for as many partitions as `input` has.
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        column: &str,
        stats: Arc<KeyStats>,
    ) -> Result<Self> {
        let schema = input.schema();
        let (column, field) = schema
            .column_with_name(column)
            .ok_or_else(|| datafusion::error::DataFusionError::Plan(format!("no {column}")))?;
        if field.data_type() != &DataType::UInt64 {
            return internal_err!("KeySketchExec sketches UInt64, not {}", field.data_type());
        }
        if stats.sketches.len() != input.output_partitioning().partition_count() {
            return internal_err!("KeySketchExec's stats are for a different partition count");
        }
        Ok(Self {
            input,
            column,
            stats,
        })
    }
}

impl DisplayAs for KeySketchExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter<'_>) -> fmt::Result {
        let name = self.input.schema().field(self.column).name().clone();
        write!(f, "KeySketchExec: {name}")
    }
}

impl ExecutionPlan for KeySketchExec {
    fn name(&self) -> &str {
        "KeySketchExec"
    }

    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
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

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return internal_err!("KeySketchExec expects exactly one child");
        };
        let column = self.input.schema().field(self.column).name().clone();
        Ok(Arc::new(KeySketchExec::try_new(
            input.clone(),
            &column,
            self.stats.clone(),
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        Ok(Box::pin(SketchStream {
            input: self.input.execute(partition, ctx)?,
            column: self.column,
            partition,
            drained: false,
            stats: self.stats.clone(),
        }))
    }
}

struct SketchStream {
    input: SendableRecordBatchStream,
    column: usize,
    /// Its slot in `stats`.
    partition: usize,
    /// Counted drained in `stats`, at the end or on drop.
    drained: bool,
    stats: Arc<KeyStats>,
}

impl SketchStream {
    fn drained(&mut self) {
        if !std::mem::replace(&mut self.drained, true) {
            self.stats.drained();
        }
    }
}

impl Stream for SketchStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let polled = self.input.poll_next_unpin(cx);
        match &polled {
            Poll::Ready(Some(Ok(batch))) => {
                let keys = batch.column(self.column).as_primitive::<UInt64Type>();
                let sketch = &self.stats.sketches[self.partition];
                sketch.lock().unwrap().absorb_slice(keys.values());
            }
            Poll::Ready(None) => self.drained(),
            _ => {}
        }
        polled
    }
}

impl RecordBatchStream for SketchStream {
    fn schema(&self) -> SchemaRef {
        self.input.schema()
    }
}

impl Drop for SketchStream {
    fn drop(&mut self) {
        self.drained();
    }
}
