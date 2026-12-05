//! Run the real native joint stack on prepared MLX tensors for migration parity.
use anyhow::{Context, Result, ensure};
use ming_layer_native::{Checkpoint, Kernels, Schedule};
use mlx_rs::{Array, Device, memory};
use serde_json::json;
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        (7..=8).contains(&a.len()),
        "usage: ming-layer-native CHECKPOINT INPUT OUTPUT BLOCKS HEAD_CHUNK FFN_CHUNK REPEATS [unfused]"
    );
    let blocks: usize = a[3].parse()?;
    let schedule = Schedule {
        head_chunk: a[4].parse()?,
        ffn_chunk: a[5].parse()?,
    };
    let repeats: usize = a[6].parse()?;
    ensure!(
        (1..=30).contains(&blocks) && repeats > 0 && repeats <= 10,
        "invalid benchmark count"
    );
    schedule.validate()?;
    let output = Path::new(&a[2]);
    ensure!(!output.exists(), "output already exists");
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let inputs = Array::load_safetensors(&a[1])?;
    let get = |k: &str| inputs.get(k).with_context(|| format!("missing input {k}"));
    let (x, ad, cos, sin) = (get("x")?, get("ad")?, get("cos")?, get("sin")?);
    mlx_rs::transforms::eval([x, ad, cos, sin])?;
    let cp = Checkpoint::open(Path::new(&a[0]))?;
    let load = Instant::now();
    let mut stack = (0..blocks)
        .map(|i| cp.block(i))
        .collect::<Result<Vec<_>>>()?;
    for block in &mut stack {
        if schedule.ffn_chunk == 0 {
            block.fuse_ffn()?;
        }
        block.materialize()?;
    }
    drop(cp);
    let load_s = load.elapsed().as_secs_f64();
    let kernels = if a.get(7).map(String::as_str) == Some("unfused") {
        None
    } else {
        Some(Kernels::new()?)
    };
    let run = || -> Result<Array> {
        let mut h = x.clone();
        for block in &stack {
            h = block.forward(&h, Some(ad), cos, sin, schedule, kernels.as_ref())?;
            h.eval()?;
        }
        Ok(h)
    };
    drop(run()?); // warm up dispatch and compilation
    memory::reset_peak_memory()?;
    let mut times = Vec::new();
    let mut y = None;
    for _ in 0..repeats {
        drop(y.take());
        let t = Instant::now();
        y = Some(run()?);
        times.push(t.elapsed().as_secs_f64());
    }
    let peak = memory::peak_memory()?;
    let y = y.context("empty result")?;
    Array::save_safetensors([("y", &y)], None, output)?;
    times.sort_by(f64::total_cmp);
    let median = if repeats % 2 == 0 {
        (times[repeats / 2 - 1] + times[repeats / 2]) / 2.
    } else {
        times[repeats / 2]
    };
    println!(
        "{}",
        json!({"fused_rope":kernels.is_some(),"blocks":blocks,"shape":x.shape(),"head_chunk":schedule.head_chunk,"ffn_chunk":schedule.ffn_chunk,"load_s":load_s,"samples_s":times,"median_s":median,"mlx_peak_bytes":peak})
    );
    Ok(())
}
