//! Native denoising CLI for prepared conditions, reference latent and initial noise.
use anyhow::{Context, Result, ensure};
use ming_layer_native::{Checkpoint, Denoiser, Schedule};
use mlx_rs::{Array, Device, memory};
use serde_json::json;
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        a.len() == 8,
        "usage: ming-dit CHECKPOINT INPUT OUTPUT STEPS UPDATES CFG HEAD_CHUNK FFN_CHUNK"
    );
    let steps: usize = a[3].parse()?;
    let updates: usize = a[4].parse()?;
    let cfg: f32 = a[5].parse()?;
    let schedule = Schedule {
        head_chunk: a[6].parse()?,
        ffn_chunk: a[7].parse()?,
    };
    schedule.validate()?;
    let out = Path::new(&a[2]);
    ensure!(!out.exists(), "output exists");
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let f = Array::load_safetensors(&a[1])?;
    let get = |k: &str| f.get(k).with_context(|| format!("missing {k}"));
    let (noise, reference, cond, cond2) = (
        get("noise")?,
        get("reference")?,
        get("cond")?,
        get("cond2")?,
    );
    mlx_rs::transforms::eval([noise, reference, cond, cond2])?;
    memory::reset_peak_memory()?;
    let start = Instant::now();
    let cp = Checkpoint::open(Path::new(&a[0]))?;
    let model = Denoiser::load(&cp)?;
    drop(cp);
    let load_s = start.elapsed().as_secs_f64();
    let load_peak = memory::peak_memory()?;
    memory::reset_peak_memory()?;
    let start = Instant::now();
    let mut last = start;
    let mut times = Vec::new();
    let result = model.sample(
        noise,
        reference,
        cond,
        cond2,
        steps,
        updates,
        cfg,
        schedule,
        true,
        |i, _| {
            let now = Instant::now();
            let dt = now.duration_since(last).as_secs_f64();
            times.push(dt);
            last = now;
            eprintln!("update {i}: {dt:.3}s");
            Ok(())
        },
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    let peak = memory::peak_memory()?;
    Array::save_safetensors([("latent", &result)], None, out)?;
    println!(
        "{}",
        json!({"schedule_steps":steps,"updates":updates,"cfg":cfg,"batch_cfg":true,"shape":result.shape(),"load_s":load_s,"load_peak_bytes":load_peak,"update_s":times,"elapsed_s":elapsed,"peak_bytes":peak})
    );
    Ok(())
}
