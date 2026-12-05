//! Native denoising CLI for prepared conditions, reference latent and initial noise.
use anyhow::{Context, Result, ensure};
use ming_layer_native::{Checkpoint, Denoiser, Schedule};
use mlx_rs::{Array, Device, memory};
use serde_json::json;
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let mut a = std::env::args().skip(1).collect::<Vec<_>>();
    let mut stream = false;
    let mut split_cfg = false;
    while let Some(flag) = a.last().map(String::as_str) {
        match flag {
            "--stream" => stream = true,
            "--split-cfg" => split_cfg = true,
            _ => break,
        }
        a.pop();
    }
    ensure!(
        (8..=11).contains(&a.len()),
        "usage: ming-dit CHECKPOINT INPUT OUTPUT STEPS UPDATES CFG HEAD_CHUNK FFN_CHUNK [TRACE_DIRECTORY|-] [START_UPDATE RESUME_LATENT] [--stream] [--split-cfg]"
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
    let trace_dir = a.get(8).filter(|v| v.as_str() != "-").map(Path::new);
    ensure!(a.len() != 10, "resume requires start update and latent");
    let start_update: usize = a.get(9).map(|v| v.parse()).transpose()?.unwrap_or(0);
    if let Some(p) = trace_dir {
        std::fs::create_dir(p)?;
    }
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
    let resume = if let Some(path) = a.get(10) {
        Some(
            Array::load_safetensors(path)?
                .remove("latent")
                .context("missing resume latent")?,
        )
    } else {
        None
    };
    let noise = resume.as_ref().unwrap_or(noise);
    mlx_rs::transforms::eval([noise, reference, cond, cond2])?;
    memory::reset_peak_memory()?;
    let start = Instant::now();
    let model = if stream {
        Denoiser::load_streamed(Path::new(&a[0]))?
    } else {
        Denoiser::load(&Checkpoint::open(Path::new(&a[0]))?)?
    };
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
        start_update,
        updates,
        cfg,
        schedule,
        !split_cfg,
        |i, _| {
            let now = Instant::now();
            let dt = now.duration_since(last).as_secs_f64();
            times.push(dt);
            last = now;
            eprintln!("update {i}: {dt:.3}s");
            Ok(())
        },
        |name, value| {
            if let Some(dir) = trace_dir {
                Array::save_safetensors(
                    [(name, value)],
                    None,
                    dir.join(format!("{name}.safetensors")),
                )?;
            }
            Ok(())
        },
    )?;
    let elapsed = start.elapsed().as_secs_f64();
    let peak = memory::peak_memory()?;
    Array::save_safetensors([("latent", &result)], None, out)?;
    println!(
        "{}",
        json!({"schedule_steps":steps,"start_update":start_update,"updates":updates,"cfg":cfg,"batch_cfg":!split_cfg,"streamed":stream,"trace":trace_dir.is_some(),"shape":result.shape(),"load_s":load_s,"load_peak_bytes":load_peak,"update_s":times,"elapsed_s":elapsed,"peak_bytes":peak})
    );
    Ok(())
}
