//! Native RGBA VAE CLI. Input PNGs for encode must already have bucket dimensions.
use anyhow::{Context, Result, ensure};
use image::{ImageFormat, RgbaImage};
use ming_layer_native::Vae;
use mlx_rs::{Array, Device, Dtype, memory, ops::indexing::TryIndexOp};
use serde_json::json;
use std::{path::Path, time::Instant};

fn rgba(y: &Array) -> Result<RgbaImage> {
    ensure!(
        y.ndim() == 4 && y.shape()[0] == 1 && y.shape()[3] == 4,
        "invalid RGBA shape"
    );
    let (h, w) = (y.shape()[1] as u32, y.shape()[2] as u32);
    let a = y.as_dtype(Dtype::Float32)?.contiguous()?;
    let data = a.try_as_slice::<f32>()?;
    ensure!(
        data.iter().all(|x| x.is_finite()),
        "non-finite decoded layer"
    );
    let bytes = data
        .iter()
        .map(|x| ((x * 0.5 + 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8)
        .collect();
    RgbaImage::from_raw(w, h, bytes).context("invalid RGBA buffer")
}
fn div255(v: u32) -> u32 {
    ((v >> 8) + v) >> 8
}
/// Fixed-point straight-alpha source-over, matching Pillow's integer rounding.
fn composite(dst: &mut RgbaImage, src: &RgbaImage) {
    for (d, s) in dst.pixels_mut().zip(src.pixels()) {
        let a = u32::from(s[3]);
        if a == 0 {
            continue;
        }
        let da = u32::from(d[3]);
        let blend = da * (255 - a);
        let outa = a * 255 + blend;
        let c1 = a * 255 * 255 * 128 / outa;
        let c2 = 255 * 128 - c1;
        for i in 0..3 {
            let t = u32::from(s[i]) * c1 + u32::from(d[i]) * c2;
            d[i] = (div255(t + (0x80 << 7)) >> 7) as u8;
        }
        d[3] = div255(outa + 0x80) as u8;
    }
}
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        a.len() == 4,
        "usage: ming-vae encode|encode-png|decode CHECKPOINT INPUT OUTPUT"
    );
    let mode = &a[0];
    let output = Path::new(&a[3]);
    ensure!(!output.exists(), "output exists");
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let start = Instant::now();
    let vae = Vae::load(Path::new(&a[1]))?;
    let load_s = start.elapsed().as_secs_f64();
    memory::reset_peak_memory()?;
    let start = Instant::now();
    match mode.as_str() {
        "encode" | "encode-png" => {
            let x = if mode == "encode" {
                Array::load_safetensors(&a[2])?
                    .remove("rgba")
                    .context("missing rgba")?
            } else {
                let im = image::open(&a[2])?.into_rgba8();
                let (w, h) = im.dimensions();
                ensure!(
                    w % 8 == 0 && h % 8 == 0,
                    "PNG must already use bucket geometry"
                );
                let values = im
                    .as_raw()
                    .iter()
                    .map(|v| f32::from(*v) / 127.5 - 1.)
                    .collect::<Vec<_>>();
                Array::from_slice(&values, &[1, h as i32, w as i32, 4]).as_dtype(Dtype::Bfloat16)?
            };
            let z = vae.encode(&x)?;
            z.eval()?;
            ensure!(
                z.is_finite()?.all(false)?.try_item_exact::<bool>()?,
                "non-finite encoded latent"
            );
            let seconds = start.elapsed().as_secs_f64();
            Array::save_safetensors([("reference", &z)], None, output)?;
            println!(
                "{}",
                json!({"mode":mode,"shape":z.shape(),"load_s":load_s,"seconds":seconds,"peak_bytes":memory::peak_memory()?})
            );
        }
        "decode" => {
            let mut f = Array::load_safetensors(&a[2])?;
            let z = if let Some(z) = f.remove("latents") {
                z
            } else {
                let z = f
                    .remove("latent")
                    .context("missing latents or full native latent")?;
                ensure!(z.ndim() == 5 && z.shape()[2] >= 2, "invalid native latent");
                z.try_index((.., .., 1.., .., ..))?
            };
            ensure!(
                z.ndim() == 5 && z.shape()[0] == 1 && z.shape()[1] == 16 && z.shape()[2] > 0,
                "invalid layer latents"
            );
            std::fs::create_dir(output)?;
            let mut layers = Vec::new();
            let mut times = Vec::new();
            for i in 0..z.shape()[2] {
                let t = Instant::now();
                let y = vae.decode(&z.try_index((.., .., i, .., ..))?)?;
                let im = rgba(&y)?;
                times.push(t.elapsed().as_secs_f64());
                im.save_with_format(
                    output.join(format!("layer-{:02}.png", i + 1)),
                    ImageFormat::Png,
                )?;
                layers.push(im);
            }
            let mut comp = RgbaImage::new(layers[0].width(), layers[0].height());
            for im in layers.iter().rev() {
                composite(&mut comp, im);
            }
            comp.save_with_format(output.join("composite.png"), ImageFormat::Png)?;
            println!(
                "{}",
                json!({"mode":mode,"width":comp.width(),"height":comp.height(),"layers":layers.len(),"load_s":load_s,"layer_s":times,"seconds":start.elapsed().as_secs_f64(),"peak_bytes":memory::peak_memory()?})
            );
        }
        _ => anyhow::bail!("unknown mode"),
    }
    Ok(())
}
