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

//! A planet (or extract) .pbf into raw level-6 cell files, as a batch job:
//! every way, then every tagged node, then every multipolygon relation as
//! area pieces (`coarse=<token>/{ways,nodes,areas}.parquet`),
//! then each stage's executed plan with its metrics, so a run shows where its
//! time went and how evenly the partitions shared it.
//!
//!   osm_cells <pbf> <cells> <report>
//!
//! `<pbf>` is a local file, or an `s3://` URL downloaded first (anonymously,
//! from `SEDONA_OSM_PBF_REGION`, us-west-2 by default: the public planet
//! bucket) into `SEDONA_WORK_DIR`. `<cells>` and `<report>` are directories or
//! object store URLs. The report holds, per stage, `plan-<stage>.txt` (the plan
//! with metrics summed over partitions, then each operator's spread over
//! partitions) and `metrics-<stage>.txt` (every partition's metrics), and
//! `log.txt`, the summary printed at the end.
//!
//! Tuning, as in the `osm_range_repartition` test: `SEDONA_MEMORY_LIMIT_GB`,
//! `SEDONA_SPILL_DIR`, `SEDONA_SPILL_MAX_GB`, `SEDONA_SPILL_COMPRESSION`,
//! `SEDONA_PROGRESS_SECS`, `SEDONA_WAY_NODES=sorted`; `OSM_CELLS_STAGES`
//! runs only some stages (comma-separated: ways, nodes, areas); `RUST_LOG=info` shows the node array and the
//! sketched cuts. `OSM_CELLS_VERSION` is printed in the report, to tell runs
//! apart.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::time::Instant;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::display::DisplayableExecutionPlan;
use datafusion::physical_plan::metrics::MetricValue;
use datafusion::physical_plan::{displayable, ExecutionPlan};
use futures::{StreamExt, TryStreamExt};
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use sedona::context::SedonaContext;
use sedona::osm_areas::raw_area_cells_plan;
use sedona::osm_cells::{
    object_store_at, raw_cells_plans_single_pass, raw_node_cells_plan, raw_way_cells_plan,
    raw_way_cells_plan_dense, write_cells, written,
};
use sedona::osm_provider::scan_progress;

/// Download in pieces this big, this many at a time.
const PIECE_BYTES: u64 = 64 << 20;
const PIECES_IN_FLIGHT: usize = 64;

/// Metrics whose spread over partitions the report shows, when an operator has
/// them: rows and compute time show skew, spills show memory pressure.
const SPREAD_METRICS: [&str; 6] = [
    "output_rows",
    "elapsed_compute",
    "scatter_input_rows",
    "scatter_send_time",
    "spill_count",
    "spilled_bytes",
];

#[tokio::main]
async fn main() -> Result<()> {
    env_logger::init();
    let args: Vec<String> = std::env::args().collect();
    let [_, pbf, cells, report] = args.as_slice() else {
        eprintln!("usage: osm_cells <pbf> <cells> <report>");
        std::process::exit(2);
    };
    let start = Instant::now();
    let mut log = String::new();
    let mut note = |line: String| {
        println!("{line}");
        log.push_str(&line);
        log.push('\n');
    };
    note(format!(
        "osm_cells {} on {} cpus: {pbf} → {cells}",
        std::env::var("OSM_CELLS_VERSION").unwrap_or_else(|_| "(unversioned)".into()),
        std::thread::available_parallelism().map_or(0, |n| n.get())
    ));

    let path = local_pbf(pbf).await?;
    note(format!(
        "pbf at {path}, {:.1} s",
        start.elapsed().as_secs_f64()
    ));

    let ctx = spilling_context().await;
    let (store, prefix) = object_store_at(&ctx.ctx, report).await?;
    let _reporter = report_progress(start);
    let stages = [
        ("ways", "ways.parquet"),
        ("nodes", "nodes.parquet"),
        ("areas", "areas.parquet"),
    ];
    let only = std::env::var("OSM_CELLS_STAGES").ok();
    let wanted = |stage: &str| {
        only.as_deref()
            .is_none_or(|s| s.split(',').any(|w| w == stage))
    };
    let stages: Vec<_> = stages
        .into_iter()
        .filter(|(stage, _)| wanted(stage))
        .collect();
    // All three stages in one pass over the file (OSM_CELLS_SINGLE_PASS=0: one
    // pass per stage, in turn), unless the ways join by sorting.
    let single_pass = stages.len() == 3
        && std::env::var("OSM_CELLS_SINGLE_PASS").as_deref() != Ok("0")
        && std::env::var("SEDONA_WAY_NODES").as_deref() != Ok("sorted");
    let mut runs = Vec::new();
    if single_pass {
        note("one pass for ways, nodes and areas".into());
        let plans = raw_cells_plans_single_pass(&ctx.ctx, &path).await?;
        runs.extend(stages.iter().zip(plans).map(|(&(s, f), p)| (s, f, p)));
    } else {
        for &(stage, file_name) in &stages {
            let plan = match stage {
                // SEDONA_WAY_NODES=sorted joins way refs to nodes by sorting
                // instead of the node array, which needs ~107 GB for any extract.
                "ways" if std::env::var("SEDONA_WAY_NODES").as_deref() == Ok("sorted") => {
                    raw_way_cells_plan(&ctx.ctx, &path).await?
                }
                "ways" => raw_way_cells_plan_dense(&ctx.ctx, &path).await?,
                "nodes" => raw_node_cells_plan(&ctx.ctx, &path).await?,
                _ => raw_area_cells_plan(&ctx.ctx, &path).await?,
            };
            runs.push((stage, file_name, plan));
        }
    }
    let write = |(stage, file_name, plan): (&'static str, &'static str, Arc<dyn ExecutionPlan>)| {
        let ctx = &ctx.ctx;
        async move {
            let stage_start = Instant::now();
            let written = write_cells(plan.clone(), ctx, cells, file_name).await;
            let took = stage_start.elapsed().as_secs_f64();
            (stage, plan, written, took, start.elapsed().as_secs_f64())
        }
    };
    // A single pass's plans feed each other, so they run at once.
    let results = if single_pass {
        futures::future::join_all(runs.into_iter().map(write)).await
    } else {
        let mut results = Vec::new();
        for run in runs {
            results.push(write(run).await);
        }
        results
    };
    for (stage, plan, written, took, at) in results {
        let (files, rows) = written?;
        note(format!(
            "{stage}: {rows} rows in {files} files, {took:.1} s (at {at:.1} s)"
        ));
        let summary = format!(
            "{}\n{}",
            DisplayableExecutionPlan::with_metrics(plan.as_ref()).indent(true),
            spread(&plan)?
        );
        println!("== {stage}\n{summary}");
        put(&store, &prefix, &format!("plan-{stage}.txt"), summary).await?;
        let full = DisplayableExecutionPlan::with_full_metrics(plan.as_ref())
            .indent(true)
            .to_string();
        put(&store, &prefix, &format!("metrics-{stage}.txt"), full).await?;
    }
    note(format!("done, {:.1} s", start.elapsed().as_secs_f64()));
    put(&store, &prefix, "log.txt", log).await
}

/// `pbf` as a local path: itself, or where an `s3://` URL was downloaded to.
async fn local_pbf(pbf: &str) -> Result<String> {
    if !pbf.starts_with("s3://") {
        return Ok(pbf.to_string());
    }
    let dir = std::env::var("SEDONA_WORK_DIR")
        .map_err(|_| DataFusionError::Configuration("an s3:// pbf needs SEDONA_WORK_DIR".into()))?;
    let region = std::env::var("SEDONA_OSM_PBF_REGION").unwrap_or_else(|_| "us-west-2".into());
    let store = AmazonS3Builder::new()
        .with_url(pbf)
        .with_region(region)
        .with_skip_signature(true)
        .build()?;
    let key = ObjectPath::from_url_path(url::Url::parse(pbf).map_err(external)?.path())?;
    let local = format!("{dir}/{}", key.filename().unwrap_or("planet.osm.pbf"));
    download(&store, &key, &local).await?;
    Ok(local)
}

/// Copies `key` to `local` in pieces fetched in parallel, each written at its
/// offset.
async fn download(store: &dyn ObjectStore, key: &ObjectPath, local: &str) -> Result<()> {
    let size = store.head(key).await?.size;
    let file = Arc::new(std::fs::File::create(local)?);
    file.set_len(size)?;
    let start = Instant::now();
    futures::stream::iter((0..size).step_by(PIECE_BYTES as usize))
        .map(|offset| {
            let file = file.clone();
            async move {
                let bytes = store
                    .get_range(key, offset..(offset + PIECE_BYTES).min(size))
                    .await?;
                file.write_all_at(&bytes, offset)?;
                Ok::<_, DataFusionError>(())
            }
        })
        .buffer_unordered(PIECES_IN_FLIGHT)
        .try_collect::<()>()
        .await?;
    let secs = start.elapsed().as_secs_f64();
    println!(
        "downloaded {:.1} GB in {secs:.0} s, {:.0} MB/s",
        size as f64 / 1e9,
        size as f64 / 1e6 / secs
    );
    Ok(())
}

/// Each operator, indented as in the plan, with how [`SPREAD_METRICS`] spread
/// over its partitions: min, median and max, and max over mean, 1.0 when even.
/// A sum hides a partition that did all the work; this shows it.
fn spread(plan: &Arc<dyn ExecutionPlan>) -> Result<String> {
    let mut out = String::from("Spread over partitions (min / median / max, max÷mean):\n");
    visit(plan, 0, &mut out);
    Ok(out)
}

fn visit(plan: &Arc<dyn ExecutionPlan>, depth: usize, out: &mut String) {
    let indent = "  ".repeat(depth);
    let _ = writeln!(
        out,
        "{indent}{}",
        displayable(plan.as_ref()).one_line().to_string().trim_end()
    );
    let mut by_name: BTreeMap<&str, (bool, Vec<usize>)> = BTreeMap::new();
    let metrics = plan.metrics().unwrap_or_default();
    for metric in metrics.iter() {
        let value = metric.value();
        if SPREAD_METRICS.contains(&value.name()) && metric.partition().is_some() {
            let is_time = matches!(
                value,
                MetricValue::ElapsedCompute(_) | MetricValue::Time { .. }
            );
            let entry = by_name.entry(value.name()).or_insert((is_time, Vec::new()));
            entry.1.push(value.as_usize());
        }
    }
    for (name, (is_time, mut values)) in by_name {
        values.sort_unstable();
        let mean = values.iter().sum::<usize>() as f64 / values.len() as f64;
        let max = *values.last().unwrap();
        let show = |v: usize| {
            if is_time {
                format!("{:.1} s", v as f64 / 1e9)
            } else {
                human(v)
            }
        };
        let _ = writeln!(
            out,
            "{indent}    {name}: {} / {} / {} over {} partitions, {:.2}",
            show(values[0]),
            show(values[values.len() / 2]),
            show(max),
            values.len(),
            if mean > 0.0 { max as f64 / mean } else { 1.0 }
        );
    }
    let _ = plan.apply_children(|child| {
        visit(child, depth + 1, out);
        Ok(TreeNodeRecursion::Continue)
    });
}

fn human(v: usize) -> String {
    match v {
        0..1_000_000 => v.to_string(),
        1_000_000..1_000_000_000 => format!("{:.1} M", v as f64 / 1e6),
        _ => format!("{:.2} G", v as f64 / 1e9),
    }
}

async fn put(
    store: &Arc<dyn ObjectStore>,
    prefix: &ObjectPath,
    name: &str,
    text: String,
) -> Result<()> {
    store.put(&prefix.clone().join(name), text.into()).await?;
    Ok(())
}

fn external(e: impl std::error::Error + Send + Sync + 'static) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

/// Prints a progress line every `SEDONA_PROGRESS_SECS` (30 by default) until
/// dropped: elapsed time, each scan's share of its blobs decoded, memory, the
/// spill directory's size, and the files and rows written so far.
fn report_progress(start: Instant) -> tokio::task::JoinHandle<()> {
    let secs = std::env::var("SEDONA_PROGRESS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let spill = std::env::var("SEDONA_SPILL_DIR").ok();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(secs));
        tick.tick().await;
        loop {
            tick.tick().await;
            let scans: Vec<_> = scan_progress()
                .into_iter()
                .map(|(name, done, total)| {
                    format!("{name} {:.0}%", 100.0 * done as f64 / total.max(1) as f64)
                })
                .collect();
            let (files, rows) = written();
            let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            println!(
                "[{:6.0} s] rss {:.1} GB, spill {:.1} GB, written {files} files {rows} rows; {}",
                start.elapsed().as_secs_f64(),
                gb(rss_bytes()),
                gb(spill.as_deref().map(dir_size).unwrap_or(0)),
                scans.join(", ")
            );
        }
    })
}

fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|line| line.starts_with("VmRSS:"))
                .and_then(|line| line.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

fn dir_size(dir: &str) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.metadata() {
            Ok(meta) if meta.is_dir() => dir_size(&entry.path().to_string_lossy()),
            Ok(meta) => meta.len(),
            Err(_) => 0,
        })
        .sum()
}

/// A context whose sorts spill instead of holding everything in memory: with
/// `SEDONA_MEMORY_LIMIT_GB` set, a fair spill pool of that size, spilling under
/// `SEDONA_SPILL_DIR`, up to `SEDONA_SPILL_MAX_GB` of disk (1500 by default).
/// Without the limit the pool is unbounded and nothing ever spills.
async fn spilling_context() -> SedonaContext {
    let mut runtime = RuntimeEnvBuilder::new();
    if let Ok(gb) = std::env::var("SEDONA_MEMORY_LIMIT_GB") {
        let bytes = gb.parse::<usize>().expect("SEDONA_MEMORY_LIMIT_GB") << 30;
        let dir = std::env::var("SEDONA_SPILL_DIR")
            .expect("SEDONA_MEMORY_LIMIT_GB needs SEDONA_SPILL_DIR, a directory on disk");
        let spill_gb: u64 = std::env::var("SEDONA_SPILL_MAX_GB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1500);
        std::fs::create_dir_all(&dir).unwrap();
        runtime = runtime
            .with_memory_pool(Arc::new(FairSpillPool::new(bytes)))
            .with_temp_file_path(dir)
            .with_max_temp_directory_size(spill_gb << 30);
    }
    let ctx = SedonaContext::new_local_interactive_with_runtime_env(runtime.build_arc().unwrap())
        .await
        .unwrap();
    // SEDONA_SPILL_COMPRESSION: uncompressed (the default), lz4_frame or zstd.
    if let Ok(codec) = std::env::var("SEDONA_SPILL_COMPRESSION") {
        ctx.ctx
            .sql(&format!(
                "SET datafusion.execution.spill_compression = '{codec}'"
            ))
            .await
            .unwrap();
    }
    ctx
}
