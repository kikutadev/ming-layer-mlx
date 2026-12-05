//! Native vision encoder on a resized RGB image.
use anyhow::{Result, ensure};
use ming_layer_native::{Vision, pack_patches};
use mlx_rs::{Array, Device, memory};
use std::{path::Path, time::Instant};
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        a.len() == 3,
        "usage: ming-vision CHECKPOINT RESIZED_RGB_PNG OUTPUT"
    );
    ensure!(!Path::new(&a[2]).exists(), "output exists");
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let t = Instant::now();
    let im = image::open(&a[1])?.into_rgb8();
    let (p, g) = pack_patches(&im)?;
    let m = Vision::load(Path::new(&a[0]))?;
    let y = m.forward(&p, g)?;
    y.eval()?;
    ensure!(
        y.is_finite()?.all(false)?.try_item_exact::<bool>()?,
        "nonfinite vision output"
    );
    let seconds = t.elapsed().as_secs_f64();
    Array::save_safetensors([("image_embeds", &y)], None, &a[2])?;
    println!(
        "{}",
        serde_json::json!({"grid":g,"shape":y.shape(),"seconds":seconds,"peak_bytes":memory::peak_memory()?})
    );
    Ok(())
}
