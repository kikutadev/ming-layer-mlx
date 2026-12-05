//! Execute the native conditioning connector from saved LLM hidden tensors.
use anyhow::{Result, ensure};
use ming_layer_native::Conditioner;
use mlx_rs::{Array, Device, memory};
use std::{path::Path, time::Instant};
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        a.len() == 4,
        "usage: ming-connector OFFICIAL_WEIGHT_DIR HIDDEN OUTPUT N_TEXT"
    );
    ensure!(!Path::new(&a[2]).exists(), "output exists");
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let t = Instant::now();
    let h = Array::load_safetensors(&a[1])?;
    let model = Conditioner::load(Path::new(&a[0]))?;
    let (cond, cond2) = model.forward(&h, a[3].parse()?)?;
    mlx_rs::transforms::eval([&cond, &cond2])?;
    for x in [&cond, &cond2] {
        ensure!(
            x.is_finite()?.all(false)?.try_item_exact::<bool>()?,
            "nonfinite conditioning"
        );
    }
    let seconds = t.elapsed().as_secs_f64();
    Array::save_safetensors([("cond", &cond), ("cond2", &cond2)], None, &a[2])?;
    println!(
        "{}",
        serde_json::json!({"cond_shape":cond.shape(),"cond2_shape":cond2.shape(),"seconds":seconds,"peak_bytes":memory::peak_memory()?})
    );
    Ok(())
}
