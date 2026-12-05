//! Native Q8 BailingMoE conditioning pass, with per-layer weight ownership.
use anyhow::{Context, Result, ensure};
use mlx_rs::{
    Array, Dtype, fast, memory, nn, ops,
    ops::indexing::{TryIndexOp, topk_axis},
};
use std::{collections::HashMap, path::Path};
type Weights = HashMap<String, Array>;
const DIM: i32 = 2048;
const PATCH: i32 = 157157;
const START: i32 = 157158;
const END: i32 = 157159;
const ROPE: &[u8; 8388608] = include_bytes!("llm_rope.bin");

fn take(w: &mut Weights, k: &str, shape: &[i32], dtype: Dtype) -> Result<Array> {
    let a = w.remove(k).with_context(|| format!("missing {k}"))?;
    ensure!(
        a.shape() == shape && a.dtype() == dtype,
        "invalid tensor {k}: {:?} {:?}",
        a.shape(),
        a.dtype()
    );
    Ok(a)
}
fn norm(w: &mut Weights, k: &str, n: i32) -> Result<Array> {
    take(w, k, &[n], Dtype::Bfloat16)
}
struct QLinear {
    w: Array,
    s: Array,
    b: Array,
}
impl QLinear {
    fn load(w: &mut Weights, p: &str, input: i32, output: i32, expert: bool) -> Result<Self> {
        let shape = |last| {
            if expert {
                vec![256, output, last]
            } else {
                vec![output, last]
            }
        };
        Ok(Self {
            w: take(w, &format!("{p}.weight"), &shape(input / 4), Dtype::Uint32)?,
            s: take(
                w,
                &format!("{p}.scales"),
                &shape(input / 64),
                Dtype::Bfloat16,
            )?,
            b: take(
                w,
                &format!("{p}.biases"),
                &shape(input / 64),
                Dtype::Bfloat16,
            )?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(ops::quantized_matmul(
            x,
            &self.w,
            &self.s,
            &self.b,
            ops::QuantizedMatmulOptions {
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
                ..Default::default()
            },
        )?)
    }
    fn gather(&self, x: &Array, idx: &Array) -> Result<Array> {
        Ok(ops::gather_qmm(
            x,
            &self.w,
            &self.s,
            &self.b,
            ops::GatherQmmOptions {
                group_size: Some(64),
                bits: Some(8),
                transpose: true,
                rhs_indices: Some(idx),
                sorted_indices: true,
                ..Default::default()
            },
        )?)
    }
}
struct Mlp {
    gate: QLinear,
    up: QLinear,
    down: QLinear,
}
impl Mlp {
    fn load(w: &mut Weights, p: &str, h: i32, expert: bool) -> Result<Self> {
        Ok(Self {
            gate: QLinear::load(w, &format!("{p}.gate_proj"), DIM, h, expert)?,
            up: QLinear::load(w, &format!("{p}.up_proj"), DIM, h, expert)?,
            down: QLinear::load(w, &format!("{p}.down_proj"), h, DIM, expert)?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        self.down
            .forward(&nn::silu(self.gate.forward(x)?)?.multiply(self.up.forward(x)?)?)
    }
    fn gather(&self, x: &Array, idx: &Array) -> Result<Array> {
        self.down.gather(
            &nn::silu(self.gate.gather(x, idx)?)?.multiply(self.up.gather(x, idx)?)?,
            idx,
        )
    }
}
struct Gate {
    w: Array,
    b: Array,
}
impl Gate {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        Ok(Self {
            w: take(w, &format!("{p}.weight"), &[256, DIM], Dtype::Float32)?,
            b: take(w, &format!("{p}.expert_bias"), &[256], Dtype::Float32)?,
        })
    }
    fn forward(
        &self,
        x: &Array,
        trace: &mut Option<&mut Weights>,
        prefix: &str,
    ) -> Result<(Array, Array)> {
        let n = x.shape()[0];
        let logits = x.as_dtype(Dtype::Float32)?.matmul(self.w.transpose()?)?;
        // Explicit stable sigmoid matches the Python wheel's FP32 rounding.
        let one = Array::from_f32(1.);
        let y = one.divide(one.add(ops::exp(ops::abs(&logits)?)?)?)?;
        let scores = ops::select(logits.lt(Array::from_f32(0.))?, &y, one.subtract(&y)?)?;
        let s = scores.add(&self.b)?;
        let g = topk_axis(s.reshape(&[n, 8, 32])?, 2, -1)?.sum_axis(-1, false)?;
        let drop = ops::argpartition_axis(&g, 3, -1)?.try_index((.., ..4))?;
        let keep = Array::ones::<f32>(&[n, 8])?.put_along_axis(
            &drop,
            Array::zeros::<f32>(&[n, 4])?,
            -1,
        )?;
        let mask = ops::broadcast_to(keep.reshape(&[n, 8, 1])?, &[n, 8, 32])?
            .reshape(&[n, 256])?
            .gt(Array::from_f32(0.))?;
        let masked = ops::select(mask, s, Array::from_f32(f32::NEG_INFINITY))?;
        let idx = ops::argpartition_axis(masked.negative()?, 7, -1)?.try_index((.., ..8))?;
        let v = scores.take_along_axis(&idx, -1)?;
        if let Some(t) = trace.as_deref_mut() {
            t.insert(format!("{prefix}_logits"), logits.clone());
            t.insert(format!("{prefix}_scores"), scores.clone());
            t.insert(format!("{prefix}_v"), v.clone());
        }
        let weights = v
            .divide(v.sum_axis(-1, true)?.add(Array::from_f32(1e-20))?)?
            .multiply(Array::from_f32(2.5))?;
        Ok((idx.as_dtype(Dtype::Uint32)?, weights))
    }
}
struct Moe {
    gate: Gate,
    image_gate: Gate,
    shared: Mlp,
    routed: Mlp,
}
impl Moe {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        Ok(Self {
            gate: Gate::load(w, &format!("{p}.gate"))?,
            image_gate: Gate::load(w, &format!("{p}.image_gate"))?,
            shared: Mlp::load(w, &format!("{p}.shared_experts"), 512, false)?,
            routed: Mlp::load(w, &format!("{p}.switch_mlp"), 512, true)?,
        })
    }
    fn forward(&self, x: &Array, mask: &Array, trace: &mut Option<&mut Weights>) -> Result<Array> {
        let n = x.shape()[1];
        let f = x.reshape(&[n, DIM])?;
        let (i, v) = self.gate.forward(&f, trace, "text")?;
        let (ii, iv) = self.image_gate.forward(&f, trace, "image")?;
        let mask = mask.reshape(&[n, 1])?;
        let idx = ops::select(&mask, ii, i)?;
        let weights = ops::select(&mask, iv, v)?;
        if let Some(t) = trace.as_deref_mut() {
            t.insert("idx".into(), idx.clone());
            t.insert("routing".into(), weights.clone());
        }
        let flat = idx.reshape(&[-1])?;
        let order = ops::argsort(&flat)?;
        let inv = ops::argsort(&order)?;
        let rows = order.floor_divide(Array::from_int(8).as_dtype(order.dtype())?)?;
        let xs = f.take_axis(rows, 0)?.reshape(&[n * 8, 1, DIM])?;
        let sorted = flat.take_axis(order, 0)?;
        let y = self
            .routed
            .gather(&xs, &sorted)?
            .take_axis(inv, 0)?
            .reshape(&[n, 8, DIM])?;
        if let Some(t) = trace.as_deref_mut() {
            t.insert("routed".into(), y.clone());
        }
        let y = y
            .as_dtype(Dtype::Float32)?
            .multiply(weights.reshape(&[n, 8, 1])?)?
            .sum_axis(1, false)?
            .as_dtype(x.dtype())?;
        let shared = self.shared.forward(x)?;
        if let Some(t) = trace.as_deref_mut() {
            t.insert("sum".into(), y.clone());
            t.insert("shared".into(), shared.clone());
        }
        Ok(y.reshape(&[1, n, DIM])?.add(shared)?)
    }
}
enum Feed {
    Dense(Mlp),
    Sparse(Box<Moe>),
}
struct Layer {
    n1: Array,
    n2: Array,
    qn: Array,
    kn: Array,
    qkv: QLinear,
    out: QLinear,
    feed: Feed,
}
fn rotate(x: &Array, c: &Array, s: &Array) -> Result<Array> {
    let r = x.try_index((.., .., .., ..64))?;
    let half = ops::concatenate(
        &[
            r.try_index((.., .., .., 32..))?.negative()?,
            r.try_index((.., .., .., ..32))?,
        ],
        -1,
    )?;
    let r = r.multiply(c)?.add(half.multiply(s)?)?;
    Ok(ops::concatenate(
        &[r, x.try_index((.., .., .., 64..))?],
        -1,
    )?)
}
impl Layer {
    fn load(w: &mut Weights, i: usize) -> Result<Self> {
        let p = format!("layers.{i}");
        Ok(Self {
            n1: norm(w, &format!("{p}.input_layernorm.weight"), DIM)?,
            n2: norm(w, &format!("{p}.post_attention_layernorm.weight"), DIM)?,
            qn: norm(w, &format!("{p}.attention.q_norm.weight"), 128)?,
            kn: norm(w, &format!("{p}.attention.k_norm.weight"), 128)?,
            qkv: QLinear::load(
                w,
                &format!("{p}.attention.query_key_value"),
                DIM,
                3072,
                false,
            )?,
            out: QLinear::load(w, &format!("{p}.attention.dense"), DIM, DIM, false)?,
            feed: if i == 0 {
                Feed::Dense(Mlp::load(w, &format!("{p}.mlp"), 5120, false)?)
            } else {
                Feed::Sparse(Box::new(Moe::load(w, &format!("{p}.mlp"))?))
            },
        })
    }
    fn forward(
        &self,
        x: &Array,
        c: &Array,
        s: &Array,
        mask: &Array,
        mut trace: Option<&mut Weights>,
    ) -> Result<Array> {
        let n = x.shape()[1];
        let h = fast::rms_norm(x, Some(&self.n1), 1e-6)?;
        let qkv = self.qkv.forward(&h)?.reshape(&[1, n, 24, 128])?;
        let q = fast::rms_norm(qkv.try_index((.., .., ..16, ..))?, Some(&self.qn), 1e-6)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = fast::rms_norm(qkv.try_index((.., .., 16..20, ..))?, Some(&self.kn), 1e-6)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = qkv
            .try_index((.., .., 20.., ..))?
            .transpose_axes(&[0, 2, 1, 3])?;
        let q = rotate(&q, c, s)?;
        let k = rotate(&k, c, s)?;
        let a = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            (128f64).powf(-0.5) as f32,
            fast::ScaledDotProductAttentionMask::Causal,
            None,
        )?;
        let h = x.add(
            self.out
                .forward(&a.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, n, DIM])?)?,
        )?;
        let f = fast::rms_norm(&h, Some(&self.n2), 1e-6)?;
        if let Some(t) = trace.as_deref_mut() {
            t.insert("attn_res".into(), h.clone());
            t.insert("mlp_in".into(), f.clone());
        }
        Ok(h.add(match &self.feed {
            Feed::Dense(m) => m.forward(&f)?,
            Feed::Sparse(m) => m.forward(&f, mask, &mut trace)?,
        })?)
    }
}
/// One input image followed by the fixed 16x16 learned query image.
fn positions(ids: &[i32], grid: [i32; 3], n_text: usize) -> Result<Vec<[i32; 3]>> {
    let [t, h, w] = grid;
    ensure!(
        t == 1 && h > 0 && w > 0 && h % 2 == 0 && w % 2 == 0 && i64::from(h) * i64::from(w) <= 4096,
        "invalid grid"
    );
    ensure!(
        n_text > 0 && ids.len() == n_text + 258 && ids.len() <= 32768,
        "invalid sequence length"
    );
    ensure!(
        ids[n_text] == START
            && ids[n_text + 257] == END
            && ids[n_text + 1..n_text + 257].iter().all(|v| *v == PATCH),
        "invalid query suffix"
    );
    let mut out = Vec::with_capacity(ids.len());
    let mut st = 0;
    let mut next = 0;
    for (gh, gw) in [(h / 2, w / 2), (1, 256)] {
        let ed = ids[st..]
            .iter()
            .position(|v| *v == PATCH)
            .context("missing image patches")?
            + st;
        ensure!(ed > 0 && ids[ed - 1] == START, "missing image start");
        let end = ed + (gh * gw) as usize;
        ensure!(
            end < ids.len() && ids[ed..end].iter().all(|v| *v == PATCH) && ids[end] == END,
            "invalid image patch sequence"
        );
        for _ in st..ed {
            out.push([next; 3]);
            next += 1;
        }
        for y in 0..gh {
            for x in 0..gw {
                out.push([next, next + y - (gh - 1) / 2, next + x - (gw - 1) / 2]);
            }
        }
        next += 1;
        st = end;
    }
    for _ in st..ids.len() {
        out.push([next; 3]);
        next += 1;
    }
    Ok(out)
}
fn rotary(pos: &[[i32; 3]]) -> Result<(Array, Array)> {
    let mut c = Vec::with_capacity(pos.len() * 64);
    let mut s = Vec::with_capacity(pos.len() * 64);
    for p in pos {
        for _ in 0..2 {
            for j in 0..32 {
                let axis = if j >= 24 {
                    0
                } else if j % 2 == 0 {
                    1
                } else {
                    2
                };
                let v = p[axis];
                let a = v.unsigned_abs() as usize;
                ensure!(a < 32768, "position out of range");
                let off = (a * 32 + j) * 8;
                let co = f32::from_le_bytes(ROPE[off..off + 4].try_into()?);
                let si = f32::from_le_bytes(ROPE[off + 4..off + 8].try_into()?);
                c.push(co);
                s.push(if v < 0 { -si } else { si });
            }
        }
    }
    let sh = [1, 1, i32::try_from(pos.len())?, 64];
    Ok((
        Array::from_slice(&c, &sh).as_dtype(Dtype::Bfloat16)?,
        Array::from_slice(&s, &sh).as_dtype(Dtype::Bfloat16)?,
    ))
}
/// Tokenize the complete expanded multimodal prompt using the published tokenizer.
pub fn build_inputs(tokenizer: &Path, prompt: &str, grid: [i32; 3]) -> Result<(Vec<i32>, usize)> {
    let [t, h, w] = grid;
    ensure!(
        t == 1 && h > 0 && w > 0 && h % 2 == 0 && w % 2 == 0 && i64::from(h) * i64::from(w) <= 4096,
        "invalid vision grid"
    );
    let n = (h * w / 4) as usize;
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer)
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let text = format!(
        "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role><image>{}</image>\n{prompt}<|role_end|><role>ASSISTANT</role>",
        "<imagePatch>".repeat(n)
    );
    let enc = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let mut ids = enc
        .get_ids()
        .iter()
        .map(|x| i32::try_from(*x))
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        ids.iter().filter(|v| **v == PATCH).count() == n,
        "unexpected image tokens in prompt"
    );
    let n_text = ids.len();
    ids.push(START);
    ids.extend(std::iter::repeat_n(PATCH, 256));
    ids.push(END);
    positions(&ids, grid, n_text)?;
    Ok((ids, n_text))
}
pub struct Llm {
    weights: Weights,
}
impl Llm {
    pub fn load(dir: &Path) -> Result<Self> {
        let mut weights = Weights::new();
        for i in 1..=4 {
            for (k, v) in
                Array::load_safetensors(dir.join(format!("llm-q8-{i:05}-of-00004.safetensors")))?
            {
                ensure!(weights.insert(k, v).is_none(), "duplicate LLM weight");
            }
        }
        Ok(Self { weights })
    }
    pub fn forward(
        mut self,
        ids: &[i32],
        grid: [i32; 3],
        n_text: usize,
        vision: &Array,
        queries: &Array,
        mut progress: impl FnMut(usize) -> Result<()>,
        trace: bool,
    ) -> Result<Weights> {
        ensure!(
            ids.iter().all(|v| (0..157184).contains(v)),
            "token out of range"
        );
        let pos = positions(ids, grid, n_text)?;
        let (c, s) = rotary(&pos)?;
        let n = i32::try_from(ids.len())?;
        let rows = ids
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (*v == PATCH).then_some(i as i32))
            .collect::<Vec<_>>();
        ensure!(
            vision.shape() == [grid[1] * grid[2] / 4, DIM]
                && queries.shape() == [256, DIM]
                && rows.len() == (vision.shape()[0] + 256) as usize,
            "invalid image embeddings"
        );
        let table = norm_embedding(&mut self.weights)?;
        let id = Array::from_slice(ids, &[n]);
        let emb = table.take_axis(&id, 0)?;
        let ix = Array::from_slice(&rows, &[rows.len() as i32]);
        let old = emb.take_axis(&ix, 0)?;
        let replacement = ops::concatenate(&[vision, queries], 0)?.as_dtype(Dtype::Bfloat16)?;
        let updated = old.add(replacement.subtract(&old)?)?;
        let ix = ops::broadcast_to(ix.reshape(&[-1, 1])?, &[rows.len() as i32, DIM])?;
        let mut h = emb.put_along_axis(ix, updated, 0)?.reshape(&[1, n, DIM])?;
        h.eval()?;
        drop(table);
        drop(emb);
        let mask = id.eq(Array::from_int(PATCH))?;
        let mut out = Weights::new();
        if trace {
            out.insert("input".into(), h.clone());
            out.insert("cos".into(), c.clone());
            out.insert("sin".into(), s.clone());
        }
        for i in 0..20 {
            if [5, 12].contains(&i) || trace && i > 0 {
                out.insert(i.to_string(), h.clone());
            }
            let layer = Layer::load(&mut self.weights, i)?;
            h = layer.forward(
                &h,
                &c,
                &s,
                &mask,
                if trace && i == 1 {
                    Some(&mut out)
                } else {
                    None
                },
            )?;
            h.eval()?;
            drop(layer);
            memory::clear_cache()?;
            progress(i + 1)?;
        }
        let n = norm(&mut self.weights, "norm.weight", DIM)?;
        h = fast::rms_norm(h, Some(&n), 1e-6)?;
        h.eval()?;
        out.insert("20".into(), h);
        ensure!(self.weights.is_empty(), "unused LLM weights");
        Ok(out)
    }
}
fn norm_embedding(w: &mut Weights) -> Result<Array> {
    take(w, "word_embeddings.weight", &[157184, DIM], Dtype::Bfloat16)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn multimodal_positions() -> Result<()> {
        let mut ids = vec![START, PATCH, PATCH, PATCH, PATCH, END, 42];
        let n = ids.len();
        ids.push(START);
        ids.extend(std::iter::repeat_n(PATCH, 256));
        ids.push(END);
        let p = positions(&ids, [1, 4, 4], n)?;
        assert_eq!(
            &p[..8],
            &[
                [0, 0, 0],
                [1, 1, 1],
                [1, 1, 2],
                [1, 2, 1],
                [1, 2, 2],
                [2, 2, 2],
                [3, 3, 3],
                [4, 4, 4]
            ]
        );
        assert_eq!(p[8], [5, 5, -122]);
        assert_eq!(p[263], [5, 5, 133]);
        assert_eq!(p[264], [6, 6, 6]);
        ids[8] = 42;
        assert!(positions(&ids, [1, 4, 4], n).is_err());
        Ok(())
    }
}
