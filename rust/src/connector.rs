//! BF16 bidirectional Qwen2 connector and direct VLM conditioning.
use crate::vision::{Linear, Weights, take};
use anyhow::{Context, Result, ensure};
use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::TryIndexOp};
use std::path::Path;

const DIM: i32 = 1536;
const HD: i32 = 128;
const LLM: i32 = 2048;
const QUERY: i32 = 256;

struct Layer {
    n1: Array,
    n2: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Layer {
    fn load(w: &mut Weights, i: usize) -> Result<Self> {
        let p = format!("model.layers.{i}");
        Ok(Self {
            n1: take(w, &format!("{p}.input_layernorm.weight"), &[DIM])?,
            n2: take(w, &format!("{p}.post_attention_layernorm.weight"), &[DIM])?,
            q: Linear::load(w, &format!("{p}.self_attn.q_proj"), DIM, DIM, true)?,
            k: Linear::load(w, &format!("{p}.self_attn.k_proj"), DIM, 2 * HD, true)?,
            v: Linear::load(w, &format!("{p}.self_attn.v_proj"), DIM, 2 * HD, true)?,
            o: Linear::load(w, &format!("{p}.self_attn.o_proj"), DIM, DIM, false)?,
            gate: Linear::load(w, &format!("{p}.mlp.gate_proj"), DIM, 8960, false)?,
            up: Linear::load(w, &format!("{p}.mlp.up_proj"), DIM, 8960, false)?,
            down: Linear::load(w, &format!("{p}.mlp.down_proj"), 8960, DIM, false)?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let l = x.shape()[1];
        let h = fast::rms_norm(x, Some(&self.n1), 1e-6)?;
        let shape = |a: Array, n: i32| a.reshape(&[1, l, n, HD])?.transpose_axes(&[0, 2, 1, 3]);
        let q = fast::rope(
            shape(self.q.forward(&h)?, 12)?,
            HD,
            false,
            1_000_000.,
            1.,
            0,
            None,
        )?;
        let k = fast::rope(
            shape(self.k.forward(&h)?, 2)?,
            HD,
            false,
            1_000_000.,
            1.,
            0,
            None,
        )?;
        let v = shape(self.v.forward(&h)?, 2)?;
        let a = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            (HD as f64).powf(-0.5) as f32,
            None,
            None,
        )?;
        let h = x.add(
            self.o
                .forward(&a.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, l, DIM])?)?,
        )?;
        let f = fast::rms_norm(&h, Some(&self.n2), 1e-6)?;
        let f = nn::silu(self.gate.forward(&f)?)?.multiply(self.up.forward(&f)?)?;
        Ok(h.add(self.down.forward(&f)?)?)
    }
}

pub struct Conditioner {
    proj_in: Linear,
    proj_out: Linear,
    direct_norm: Array,
    direct: Linear,
    queries: Array,
    norm: Array,
    layers: Vec<Layer>,
}
impl Conditioner {
    pub fn load(dir: &Path) -> Result<Self> {
        let mut p = Array::load_safetensors(dir.join("model.safetensors"))?;
        let proj_in = Linear::load(&mut p, "proj_in", LLM, DIM, true)?;
        let proj_out = Linear::load(&mut p, "proj_out", DIM, 2560, true)?;
        let direct_norm = take(&mut p, "proj_directvlm.0.weight", &[6144])?;
        let direct = Linear::load(&mut p, "proj_directvlm.1", 6144, 3840, true)?;
        let queries = take(&mut p, "query_tokens_dict.16x16", &[QUERY, LLM])?;
        ensure!(p.is_empty(), "unused conditioning projection weights");
        let mut w = Weights::new();
        for name in [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ] {
            for (k, v) in Array::load_safetensors(dir.join(name))? {
                if k == "lm_head.weight" || k == "model.embed_tokens.weight" {
                    continue;
                }
                ensure!(w.insert(k, v).is_none(), "duplicate connector tensor");
            }
        }
        let norm = take(&mut w, "model.norm.weight", &[DIM])?;
        let layers = (0..28)
            .map(|i| Layer::load(&mut w, i))
            .collect::<Result<_>>()?;
        ensure!(w.is_empty(), "unused connector weights");
        Ok(Self {
            proj_in,
            proj_out,
            direct_norm,
            direct,
            queries,
            norm,
            layers,
        })
    }
    pub fn query_tokens(&self) -> &Array {
        &self.queries
    }
    /// The only published query scale is 16x16. The prompt is followed
    /// by one start token, 256 query rows, and one end token.
    pub fn forward(&self, hidden: &Weights, n_text: i32) -> Result<(Array, Array)> {
        ensure!(
            n_text > 0 && n_text <= 32768 - QUERY - 2,
            "invalid prompt length"
        );
        let get = |k: &str| -> Result<&Array> {
            let h = hidden
                .get(k)
                .with_context(|| format!("missing hidden layer {k}"))?;
            ensure!(
                h.shape() == [1, n_text + QUERY + 2, LLM] && h.dtype() == Dtype::Bfloat16,
                "invalid hidden shape or dtype {k}"
            );
            Ok(h)
        };
        let (a, b, c) = (get("5")?, get("12")?, get("20")?);
        let mut x =
            self.proj_in
                .forward(&c.try_index((.., n_text + 1..n_text + 1 + QUERY, ..))?)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
            x.eval()?;
        }
        let cond = self
            .proj_out
            .forward(&fast::rms_norm(&x, Some(&self.norm), 1e-6)?)?;
        let h = ops::concatenate(
            &[
                a.try_index((.., ..n_text, ..))?,
                b.try_index((.., ..n_text, ..))?,
                c.try_index((.., ..n_text, ..))?,
            ],
            -1,
        )?;
        let cond2 = self
            .direct
            .forward(&fast::rms_norm(&h, Some(&self.direct_norm), 1e-5)?)?;
        Ok((cond, cond2))
    }
}
