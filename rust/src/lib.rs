//! Native BF16 Ming DiT joint blocks. No Python runtime.
use anyhow::{Context, Result, ensure};
use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::TryIndexOp};
use std::{collections::HashMap, path::Path};
mod connector;
mod dit;
mod kernels;
mod llm;
mod preprocess;
mod rgba;
mod rng;
mod vae;
mod vision;
pub use connector::Conditioner;
pub use dit::{Denoiser, schedule_sigmas};
pub use kernels::Kernels;
pub use llm::{Llm, build_inputs};
pub use preprocess::{bucket, reference_image, vision_image};
pub use rgba::{composite, rgba};
pub use rng::initial_noise;
pub use vae::Vae;
pub use vision::{Vision, pack_patches};

const DIM: i32 = 3840;
const HEADS: i32 = 30;
const D: i32 = 128;
const FF: i32 = 10240;
const EPS: f32 = 1e-5;

pub struct Checkpoint {
    tensors: HashMap<String, Array>,
}
impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            tensors: Array::load_safetensors(path)?,
        })
    }
    fn take(&self, key: &str, shape: &[i32]) -> Result<Array> {
        let a = self
            .tensors
            .get(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            a.shape() == shape && a.dtype() == Dtype::Bfloat16,
            "invalid BF16 tensor {key}: {:?}",
            a.shape()
        );
        Ok(a.clone())
    }
    pub fn block(&self, index: usize) -> Result<Block> {
        ensure!(index < 30, "joint block index out of range");
        self.block_prefix(&format!("layers.{index}"), true)
    }
    fn block_prefix(&self, p: &str, modulation: bool) -> Result<Block> {
        let get = |key: &str, shape: &[i32]| self.take(&format!("{p}.{key}"), shape);
        Ok(Block {
            qkv: get("attention.qkv.weight", &[3 * DIM, DIM])?,
            out: get("attention.out.weight", &[DIM, DIM])?,
            qn: get("attention.q_norm.weight", &[D])?,
            kn: get("attention.k_norm.weight", &[D])?,
            n1: get("attention_norm1.weight", &[DIM])?,
            n2: get("attention_norm2.weight", &[DIM])?,
            n3: get("ffn_norm1.weight", &[DIM])?,
            n4: get("ffn_norm2.weight", &[DIM])?,
            gate: GateUp::Split(
                get("feed_forward.w1.weight", &[FF, DIM])?,
                get("feed_forward.w3.weight", &[FF, DIM])?,
            ),
            w2: get("feed_forward.w2.weight", &[DIM, FF])?,
            modulation: if modulation {
                Some((
                    get("adaLN_modulation.0.weight", &[4 * DIM, 256])?,
                    get("adaLN_modulation.0.bias", &[4 * DIM])?,
                ))
            } else {
                None
            },
        })
    }
}

pub struct Block {
    qkv: Array,
    out: Array,
    qn: Array,
    kn: Array,
    n1: Array,
    n2: Array,
    n3: Array,
    n4: Array,
    gate: GateUp,
    w2: Array,
    modulation: Option<(Array, Array)>,
}

enum GateUp {
    Split(Array, Array),
    Packed(Array),
}

#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    /// Number of independent heads evaluated together; zero means all.
    pub head_chunk: i32,
    /// Number of FFN token rows evaluated together; zero means all.
    pub ffn_chunk: i32,
}
impl Schedule {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (0..=HEADS).contains(&self.head_chunk) && self.ffn_chunk >= 0,
            "invalid chunk size"
        );
        Ok(())
    }
}

fn linear(x: &Array, w: &Array) -> Result<Array> {
    Ok(x.matmul(w.transpose()?)?)
}
fn norm(x: &Array, w: &Array) -> Result<Array> {
    Ok(fast::rms_norm(x, Some(w), EPS)?)
}

/// Interleaved complex pairs, FP32 rotary arithmetic, BF16 output.
fn rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let (b, h, l, d) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let xf = x.as_dtype(Dtype::Float32)?.reshape(&[b, h, l, d / 2, 2])?;
    let re = xf.try_index((.., .., .., .., 0))?;
    let im = xf.try_index((.., .., .., .., 1))?;
    let c = cos.reshape(&[1, 1, l, d / 2])?;
    let s = sin.reshape(&[1, 1, l, d / 2])?;
    let yr = re.multiply(&c)?.subtract(im.multiply(&s)?)?;
    let yi = re.multiply(&s)?.add(im.multiply(&c)?)?;
    Ok(ops::stack(&[yr, yi], -1)?
        .reshape(&[b, h, l, d])?
        .as_dtype(x.dtype())?)
}

impl Block {
    pub fn fuse_ffn(&mut self) -> Result<()> {
        if let GateUp::Split(w1, w3) = &self.gate {
            let packed = ops::concatenate(&[w1, w3], 0)?;
            packed.eval()?;
            self.gate = GateUp::Packed(packed);
        }
        Ok(())
    }
    pub fn materialize(&self) -> Result<()> {
        let mut tensors = vec![
            &self.qkv, &self.out, &self.qn, &self.kn, &self.n1, &self.n2, &self.n3, &self.n4,
            &self.w2,
        ];
        match &self.gate {
            GateUp::Split(a, b) => tensors.extend([a, b]),
            GateUp::Packed(p) => tensors.push(p),
        }
        if let Some((w, b)) = &self.modulation {
            tensors.extend([w, b]);
        }
        Ok(mlx_rs::transforms::eval(tensors)?)
    }

    fn attention(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        chunk: i32,
        kernels: Option<&Kernels>,
    ) -> Result<Array> {
        let (b, l) = (x.shape()[0], x.shape()[1]);
        let chunk = if chunk == 0 { HEADS } else { chunk };
        let mut parts = Vec::new();
        if chunk == HEADS {
            let projection = linear(x, &self.qkv)?;
            let (q, k, v) = if let Some(kernels) = kernels {
                kernels.packed(&projection, &self.qn, &self.kn, cos, sin, HEADS)?
            } else {
                let qkv = projection.reshape(&[b, l, 3, HEADS, D])?;
                let q = qkv.try_index((.., .., 0, .., ..))?;
                let k = qkv.try_index((.., .., 1, .., ..))?;
                let v = qkv.try_index((.., .., 2, .., ..))?;
                (
                    rope(
                        &norm(&q, &self.qn)?.transpose_axes(&[0, 2, 1, 3])?,
                        cos,
                        sin,
                    )?,
                    rope(
                        &norm(&k, &self.kn)?.transpose_axes(&[0, 2, 1, 3])?,
                        cos,
                        sin,
                    )?,
                    v.transpose_axes(&[0, 2, 1, 3])?,
                )
            };
            let o =
                fast::scaled_dot_product_attention(&q, &k, &v, (D as f32).powf(-0.5), None, None)?;
            return linear(
                &o.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, DIM])?,
                &self.out,
            );
        }
        x.eval()?;
        for start in (0..HEADS).step_by(chunk as usize) {
            let end = (start + chunk).min(HEADS);
            let n = end - start;
            let a = start * D;
            let z = end * D;
            let q = linear(x, &self.qkv.try_index((a..z, ..))?)?.reshape(&[b, l, n, D])?;
            let k =
                linear(x, &self.qkv.try_index((DIM + a..DIM + z, ..))?)?.reshape(&[b, l, n, D])?;
            let v = linear(x, &self.qkv.try_index((2 * DIM + a..2 * DIM + z, ..))?)?
                .reshape(&[b, l, n, D])?;
            let (q, k) = if let Some(kernels) = kernels {
                (
                    kernels.qk(&q, &self.qn, cos, sin)?,
                    kernels.qk(&k, &self.kn, cos, sin)?,
                )
            } else {
                (
                    rope(
                        &norm(&q, &self.qn)?.transpose_axes(&[0, 2, 1, 3])?,
                        cos,
                        sin,
                    )?,
                    rope(
                        &norm(&k, &self.kn)?.transpose_axes(&[0, 2, 1, 3])?,
                        cos,
                        sin,
                    )?,
                )
            };
            let v = v.transpose_axes(&[0, 2, 1, 3])?;
            let o =
                fast::scaled_dot_product_attention(&q, &k, &v, (D as f32).powf(-0.5), None, None)?
                    .transpose_axes(&[0, 2, 1, 3])?
                    .reshape(&[b, l, n * D])?;
            o.eval()?;
            parts.push(o);
        }
        linear(&ops::concatenate(&parts, -1)?, &self.out)
    }

    fn ffn(&self, x: &Array, chunk: i32) -> Result<Array> {
        let f = |a: &Array| -> Result<Array> {
            let (gate, up) = match &self.gate {
                GateUp::Packed(w) => {
                    let p = linear(a, w)?;
                    (p.try_index((.., .., ..FF))?, p.try_index((.., .., FF..))?)
                }
                GateUp::Split(w1, w3) => (linear(a, w1)?, linear(a, w3)?),
            };
            linear(&nn::silu(gate)?.multiply(up)?, &self.w2)
        };
        let l = x.shape()[1];
        if chunk == 0 || l <= chunk {
            return f(x);
        }
        x.eval()?;
        let mut parts = Vec::new();
        for start in (0..l).step_by(chunk as usize) {
            let out = f(&x.try_index((.., start..(start + chunk).min(l), ..))?)?;
            out.eval()?;
            parts.push(out);
        }
        Ok(ops::concatenate(&parts, 1)?)
    }

    /// Learned-padding joint attention; all sequence positions remain visible.
    pub fn forward(
        &self,
        x: &Array,
        ad: Option<&Array>,
        cos: &Array,
        sin: &Array,
        s: Schedule,
        kernels: Option<&Kernels>,
    ) -> Result<Array> {
        s.validate()?;
        ensure!(
            x.ndim() == 3 && x.shape()[2] == DIM && x.dtype() == Dtype::Bfloat16,
            "invalid joint input"
        );
        let (b, l) = (x.shape()[0], x.shape()[1]);
        ensure!(b > 0 && l > 0, "empty activation");
        ensure!(
            cos.shape() == [l, D / 2]
                && sin.shape() == [l, D / 2]
                && cos.dtype() == Dtype::Float32
                && sin.dtype() == Dtype::Float32,
            "invalid rotary tables"
        );
        let Some((modw, modb)) = &self.modulation else {
            ensure!(ad.is_none(), "unexpected modulation on context block");
            let a = self.attention(&norm(x, &self.n1)?, cos, sin, s.head_chunk, kernels)?;
            let h = x.add(norm(&a, &self.n2)?)?;
            let f = self.ffn(&norm(&h, &self.n3)?, s.ffn_chunk)?;
            return Ok(h.add(norm(&f, &self.n4)?)?);
        };
        let ad = ad.context("missing timestep modulation")?;
        ensure!(
            ad.shape() == [b, 256] && ad.dtype() == Dtype::Bfloat16,
            "invalid timestep modulation"
        );
        let m = ops::addmm(modb, ad, modw.transpose()?, None, None)?.reshape(&[b, 1, 4 * DIM])?;
        let one = Array::from_f32(1.).as_dtype(Dtype::Bfloat16)?;
        let sm = m.try_index((.., .., ..DIM))?.add(&one)?;
        let gm = ops::tanh(m.try_index((.., .., DIM..2 * DIM))?)?;
        let sf = m.try_index((.., .., 2 * DIM..3 * DIM))?.add(&one)?;
        let gf = ops::tanh(m.try_index((.., .., 3 * DIM..))?)?;
        let a = self.attention(
            &norm(x, &self.n1)?.multiply(sm)?,
            cos,
            sin,
            s.head_chunk,
            kernels,
        )?;
        let h = x.add(norm(&a, &self.n2)?.multiply(gm)?)?;
        let f = self.ffn(&norm(&h, &self.n3)?.multiply(sf)?, s.ffn_chunk)?;
        Ok(h.add(norm(&f, &self.n4)?.multiply(gf)?)?)
    }
}
