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

//! One scan feeding two plans: [`tee`] puts a [`TeeExec`] over a plan, passing
//! every batch on as is and sending what a function makes of it (some of its
//! rows, its columns reshaped) into a channel per partition, which a
//! [`ChannelSourceExec`] reads as another plan's input.
//!
//! ```text
//!  scan ─→ TeeExec ─→ (this plan, unchanged)
//!             └─ side(batch) ─→ channel per partition ─→ ChannelSourceExec ─→ (another plan)
//! ```
//!
//! The channels are bounded, so both plans must run at once: a side nobody
//! reads holds up the tee. A side partition ends when its tee partition does.
use std::fmt::{self, Formatter};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_datafusion_err, internal_err, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties, SendableRecordBatchStream,
};
use futures::StreamExt;
use tokio::sync::mpsc;

/// Batches in flight per side partition.
const CHANNEL_CAPACITY: usize = 2;

/// What the side gets of a batch: `None` (or no rows) sends nothing.
pub type SideFn = Arc<dyn Fn(&RecordBatch) -> Result<Option<RecordBatch>> + Send + Sync>;

type Sender = mpsc::Sender<Result<RecordBatch>>;
type Receiver = mpsc::Receiver<Result<RecordBatch>>;

/// `input` teed: the plan to use in its place, and the side's source, whose
/// batches have `side_schema`.
pub fn tee(
    input: Arc<dyn ExecutionPlan>,
    name: &str,
    side_schema: SchemaRef,
    side: SideFn,
) -> (Arc<dyn ExecutionPlan>, Arc<dyn ExecutionPlan>) {
    let partitions = input.output_partitioning().partition_count();
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..partitions)
        .map(|_| {
            let (s, r) = mpsc::channel(CHANNEL_CAPACITY);
            (Some(s), Some(r))
        })
        .unzip();
    let tee = TeeExec {
        input,
        name: name.to_string(),
        side,
        senders: Arc::new(Mutex::new(senders)),
    };
    let properties = PlanProperties::new(
        EquivalenceProperties::new(side_schema.clone()),
        Partitioning::UnknownPartitioning(partitions),
        EmissionType::Incremental,
        Boundedness::Bounded,
    );
    let source = ChannelSourceExec {
        name: name.to_string(),
        schema: side_schema,
        receivers: Arc::new(Mutex::new(receivers)),
        properties: Arc::new(properties),
    };
    (Arc::new(tee), Arc::new(source))
}

pub struct TeeExec {
    input: Arc<dyn ExecutionPlan>,
    name: String,
    side: SideFn,
    senders: Arc<Mutex<Vec<Option<Sender>>>>,
}

impl fmt::Debug for TeeExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "TeeExec({})", self.name)
    }
}

impl DisplayAs for TeeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        write!(f, "TeeExec: {}", self.name)
    }
}

impl ExecutionPlan for TeeExec {
    fn name(&self) -> &str {
        "TeeExec"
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
            return internal_err!("TeeExec expects exactly one child");
        };
        // The same channels: the side's source is already wired to them.
        Ok(Arc::new(TeeExec {
            input: input.clone(),
            name: self.name.clone(),
            side: self.side.clone(),
            senders: self.senders.clone(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let sender = self.senders.lock().unwrap()[partition]
            .take()
            .ok_or_else(|| internal_datafusion_err!("TeeExec partition {partition} run twice"))?;
        let input = self.input.execute(partition, ctx)?;
        let side = self.side.clone();
        // The sender goes when the input ends (or fails), ending the side's
        // partition, whether or not this stream is dropped then.
        let stream =
            futures::stream::unfold((input, Some(sender)), move |(mut input, mut sender)| {
                let side = side.clone();
                async move {
                    let batch = match input.next().await? {
                        Ok(batch) => batch,
                        Err(e) => {
                            if let Some(s) = sender.take() {
                                let _ = s.send(Err(internal_datafusion_err!("tee: {e}"))).await;
                            }
                            return Some((Err(e), (input, None)));
                        }
                    };
                    if let Some(s) = &sender {
                        match side(&batch) {
                            Ok(Some(part)) if part.num_rows() > 0 => {
                                // A closed side (its reader gone) just stops getting rows.
                                let _ = s.send(Ok(part)).await;
                            }
                            Ok(_) => {}
                            Err(e) => {
                                let _ = s.send(Err(internal_datafusion_err!("tee: {e}"))).await;
                                return Some((Err(e), (input, None)));
                            }
                        }
                    }
                    Some((Ok(batch), (input, sender)))
                }
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}

pub struct ChannelSourceExec {
    name: String,
    schema: SchemaRef,
    receivers: Arc<Mutex<Vec<Option<Receiver>>>>,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for ChannelSourceExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "ChannelSourceExec({})", self.name)
    }
}

impl DisplayAs for ChannelSourceExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        write!(f, "ChannelSourceExec: {}", self.name)
    }
}

impl ExecutionPlan for ChannelSourceExec {
    fn name(&self) -> &str {
        "ChannelSourceExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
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
        if !children.is_empty() {
            return internal_err!("ChannelSourceExec has no children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let receiver = self.receivers.lock().unwrap()[partition]
            .take()
            .ok_or_else(|| {
                internal_datafusion_err!("ChannelSourceExec partition {partition} run twice")
            })?;
        let stream = futures::stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|batch| (batch, receiver))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}
