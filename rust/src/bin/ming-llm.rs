//! Native Q8 conditioner from reference token IDs and image embeddings.
use anyhow::{Context, Result, ensure};
use ming_layer_native::{Llm, build_inputs};
use mlx_rs::{Array, Device, memory};
use std::{path::Path, time::Instant};
fn main() -> Result<()> {
    let a = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        (4..=5).contains(&a.len()),
        "usage: ming-llm WEIGHTS_DIR INPUT METADATA_JSON OUTPUT [trace]"
    );
    ensure!(!Path::new(&a[3]).exists(), "output exists");
    unsafe {
        Device::set_default(&Device::gpu())?;
    }
    memory::set_cache_limit(512 << 20)?;
    let t = Instant::now();
    let f = Array::load_safetensors(&a[1])?;
    let get = |k: &str| f.get(k).with_context(|| format!("missing {k}"));
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let grid: [i32; 3] = serde_json::from_value(meta["grid"].clone())?;
    let prompt = meta["prompt"].as_str().context("missing prompt")?;
    let (ids, n_text) = build_inputs(
        &Path::new(&a[0]).join("official/tokenizer.json"),
        prompt,
        grid,
    )?;
    if let Some(expected) = f.get("ids") {
        ensure!(
            ids == expected.try_as_slice::<i32>()?,
            "tokenizer reference mismatch"
        );
        ensure!(
            Some(n_text as u64) == meta["n_text"].as_u64(),
            "prompt length mismatch"
        );
    }
    let mut projection =
        Array::load_safetensors(Path::new(&a[0]).join("official/model.safetensors"))?;
    let queries = projection
        .remove("query_tokens_dict.16x16")
        .context("missing queries")?;
    drop(projection);
    let llm = Llm::load(&Path::new(&a[0]).join("llm"))?;
    let h = llm.forward(
        &ids,
        grid,
        n_text,
        get("image_embeds")?,
        &queries,
        |i| {
            eprintln!("layer {i}");
            Ok(())
        },
        a.get(4).map(String::as_str) == Some("trace"),
    )?;
    for v in h.values() {
        ensure!(
            v.is_finite()?.all(false)?.try_item_exact::<bool>()?,
            "nonfinite hidden states"
        );
    }
    let seconds = t.elapsed().as_secs_f64();
    Array::save_safetensors(h.iter().map(|(k, v)| (k.as_str(), v)), None, &a[3])?;
    println!(
        "{}",
        serde_json::json!({"tokens":ids.len(),"seconds":seconds,"peak_bytes":memory::peak_memory()?})
    );
    Ok(())
}
