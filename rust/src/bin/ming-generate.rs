//! End-to-end native PNG-to-RGBA generation. All model stages execute in Rust.
use anyhow::{Result, ensure};
use image::{ImageFormat, RgbaImage};
use ming_layer_native::{
    Checkpoint, Conditioner, Denoiser, Llm, Schedule, Vae, Vision, bucket, build_inputs, composite,
    initial_noise, pack_patches, reference_image, rgba, vision_image,
};
use mlx_rs::{Array, Device, Dtype, memory, ops::indexing::TryIndexOp};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

fn phase(report: &mut Value, name: &str, start: Instant) -> Result<()> {
    report[name] =
        json!({"seconds":start.elapsed().as_secs_f64(),"mlx_peak_bytes":memory::peak_memory()?});
    eprintln!("{name}: {}", report[name]);
    memory::clear_cache()?;
    memory::reset_peak_memory()?;
    Ok(())
}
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
        (8..=9).contains(&a.len()),
        "usage: ming-generate WEIGHTS PNG PROMPT_FILE OUT LAYERS RESOLUTION STEPS SEED [prepare] [--stream] [--split-cfg]"
    );
    let weights = Path::new(&a[0]);
    let out = Path::new(&a[3]);
    let layers: i32 = a[4].parse()?;
    let resolution: u32 = a[5].parse()?;
    let steps: usize = a[6].parse()?;
    let seed: u64 = a[7].parse()?;
    ensure!(
        (1..=12).contains(&layers) && (2..=100).contains(&steps),
        "invalid generation parameters"
    );
    let prepare = a.get(8).map(String::as_str) == Some("prepare");
    ensure!(a.len() == 8 || prepare, "unknown option");
    ensure!(!out.exists(), "output exists");
    let start = Instant::now();
    let im = image::open(&a[1])?;
    let prompt = std::fs::read_to_string(&a[2])?;
    let (h, w) = bucket(im.height(), im.width(), resolution)?;
    let rgb = vision_image(&im.to_rgb8())?;
    let reference = reference_image(&im.to_rgba8(), w, h)?;
    std::fs::create_dir_all(out)?;
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let mut report = json!({"mode":if prepare{"prepare"}else{"full"},"bucket":[h,w],"layers":layers,"steps":steps,"cfg":2.0,"seed":seed,"source_geometry":[im.height(),im.width()]});
    memory::reset_peak_memory()?;
    let t = Instant::now();
    let vision = {
        let (patch, grid) = pack_patches(&rgb)?;
        let v = Vision::load(&weights.join("vision.safetensors"))?.forward(&patch, grid)?;
        v.eval()?;
        (v, grid)
    };
    phase(&mut report, "vision", t)?;
    let t = Instant::now();
    let (ids, n_text) = build_inputs(&weights.join("official/tokenizer.json"), &prompt, vision.1)?;
    let query = Array::load_safetensors(weights.join("official/model.safetensors"))?
        .remove("query_tokens_dict.16x16")
        .ok_or_else(|| anyhow::anyhow!("missing query tokens"))?
        .as_dtype(Dtype::Bfloat16)?;
    let hidden = Llm::load(&weights.join("llm"))?.forward(
        &ids,
        vision.1,
        n_text,
        &vision.0,
        &query,
        |_| Ok(()),
        false,
    )?;
    drop(vision);
    drop(query);
    phase(&mut report, "llm", t)?;
    let t = Instant::now();
    let (cond, cond2) =
        Conditioner::load(&weights.join("official"))?.forward(&hidden, n_text as i32)?;
    mlx_rs::transforms::eval([&cond, &cond2])?;
    drop(hidden);
    phase(&mut report, "connector", t)?;
    let t = Instant::now();
    let vals = reference
        .as_raw()
        .iter()
        .map(|v| f32::from(*v) / 127.5 - 1.)
        .collect::<Vec<_>>();
    let x = Array::from_slice(&vals, &[1, h as i32, w as i32, 4]).as_dtype(Dtype::Bfloat16)?;
    let z = Vae::load(&weights.join("vae.safetensors"))?.encode(&x)?;
    let noise = initial_noise(layers + 1, h as i32 / 8, w as i32 / 8, seed)?;
    mlx_rs::transforms::eval([&z, &noise])?;
    phase(&mut report, "reference", t)?;
    if prepare {
        rgb.save_with_format(out.join("vision.png"), ImageFormat::Png)?;
        reference.save_with_format(out.join("reference.png"), ImageFormat::Png)?;
        Array::save_safetensors(
            [
                ("cond", &cond),
                ("cond2", &cond2),
                ("reference", &z),
                ("noise", &noise),
            ],
            None,
            out.join("input.safetensors"),
        )?;
    } else {
        let t = Instant::now();
        let path = weights.join("dit/ming_image_0.2_design_layer_bf16.safetensors");
        let model = if stream {
            Denoiser::load_streamed(&path)?
        } else {
            Denoiser::load(&Checkpoint::open(&path)?)?
        };
        report["streamed"] = json!(stream);
        report["batch_cfg"] = json!(!split_cfg);
        phase(&mut report, "dit_load", t)?;
        let t = Instant::now();
        let mut last = t;
        let mut times = Vec::new();
        let latent = model.sample(
            &noise,
            &z,
            &cond,
            &cond2,
            steps,
            0,
            steps - 1,
            2.,
            Schedule {
                head_chunk: if split_cfg { 10 } else { 0 },
                ffn_chunk: if split_cfg { 2048 } else { 0 },
            },
            !split_cfg,
            |i, _| {
                let now = Instant::now();
                times.push(now.duration_since(last).as_secs_f64());
                last = now;
                eprintln!("update {i}: {:.3}s", times.last().unwrap());
                Ok(())
            },
            |_, _| Ok(()),
        )?;
        drop(model);
        drop(noise);
        drop(z);
        drop(cond);
        drop(cond2);
        phase(&mut report, "dit", t)?;
        report["step_s"] = json!(times);
        let latent = latent.try_index((.., .., 1.., .., ..))?;
        Array::save_safetensors(
            [("latents", &latent)],
            None,
            out.join("latents.safetensors"),
        )?;
        let t = Instant::now();
        let vae = Vae::load(&weights.join("vae.safetensors"))?;
        let mut images = Vec::new();
        for i in 0..layers {
            let y = vae.decode(&latent.try_index((.., .., i, .., ..))?)?;
            let im = rgba(&y)?;
            im.save_with_format(
                out.join(format!("layer-{:02}.png", i + 1)),
                ImageFormat::Png,
            )?;
            images.push(im);
        }
        let mut comp = RgbaImage::new(w, h);
        for im in images.iter().rev() {
            composite(&mut comp, im);
        }
        comp.save_with_format(out.join("composite.png"), ImageFormat::Png)?;
        phase(&mut report, "decode_export", t)?;
    }
    report["total_s"] = json!(start.elapsed().as_secs_f64());
    std::fs::write(
        out.join("result.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    println!("{}", report);
    Ok(())
}
