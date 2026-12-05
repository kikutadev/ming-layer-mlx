//! Single-image BF16 vision tower with native patch packing and window layout.
use anyhow::{Context, Result, ensure};
use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::TryIndexOp};
use std::{collections::HashMap, path::Path};

pub(crate) type Weights = HashMap<String, Array>;
pub(crate) fn take(w: &mut Weights, key: &str, shape: &[i32]) -> Result<Array> {
    let a = w.remove(key).with_context(|| format!("missing {key}"))?;
    ensure!(
        a.shape() == shape,
        "invalid shape for {key}: {:?}",
        a.shape()
    );
    let a = a.as_dtype(Dtype::Bfloat16)?;
    a.eval()?;
    Ok(a)
}
pub(crate) struct Linear {
    w: Array,
    b: Option<Array>,
}
impl Linear {
    pub(crate) fn load(
        w: &mut Weights,
        key: &str,
        input: i32,
        output: i32,
        bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            w: take(w, &format!("{key}.weight"), &[output, input])?,
            b: if bias {
                Some(take(w, &format!("{key}.bias"), &[output])?)
            } else {
                None
            },
        })
    }
    pub(crate) fn forward(&self, x: &Array) -> Result<Array> {
        let w = self.w.transpose()?;
        Ok(match &self.b {
            Some(b) => ops::addmm(b, x, w, None, None)?,
            None => x.matmul(w)?,
        })
    }
}
pub(crate) fn l2(x: &Array) -> Result<Array> {
    let f = x.as_dtype(Dtype::Float32)?;
    let n = f.multiply(&f)?.sum_axis(-1, true)?.sqrt()?;
    Ok(x.divide(ops::maximum(n, Array::from_f32(1e-12))?.as_dtype(x.dtype())?)?)
}
const DIM: i32 = 1280;
const HEADS: i32 = 16;
const HD: i32 = 80;
const PATCH: i32 = 14;
const PATCH_WIDTH: i32 = 1176;
const MERGED: i32 = 5120;
const MAX_POS: usize = 2048;
const ROPE: &[u8; 327680] = include_bytes!("vision_rope.bin");

/// Input must already have the processor's resize geometry. Identical RGB
/// pixels yield the same normalized patch order as the Python processor.
pub fn pack_patches(rgb: &image::RgbImage) -> Result<(Array, [i32; 3])> {
    let (w, h) = rgb.dimensions();
    ensure!(
        w >= 28 && h >= 28 && w % 28 == 0 && h % 28 == 0,
        "expected merge-aligned resized RGB"
    );
    let (gh, gw) = (i32::try_from(h / 14)?, i32::try_from(w / 14)?);
    ensure!(
        gh as usize <= MAX_POS && gw as usize <= MAX_POS && i64::from(gh) * i64::from(gw) <= 4096,
        "unsupported grid"
    );
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.26130258, 0.27577711];
    let mut values = Vec::with_capacity((gh * gw * PATCH_WIDTH) as usize);
    for y in (0..gh).step_by(2) {
        for x in (0..gw).step_by(2) {
            for dy in 0..2 {
                for dx in 0..2 {
                    for c in 0..3 {
                        for _t in 0..2 {
                            for py in 0..PATCH {
                                for px in 0..PATCH {
                                    let p = rgb.get_pixel(
                                        ((x + dx) * PATCH + px) as u32,
                                        ((y + dy) * PATCH + py) as u32,
                                    );
                                    values.push((f32::from(p[c]) / 255. - mean[c]) / std[c]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((
        Array::from_slice(&values, &[gh * gw, PATCH_WIDTH]),
        [1, gh, gw],
    ))
}

struct Layout {
    tokens: Array,
    inverse: Array,
    cos: Array,
    sin: Array,
    mask: Array,
}
impl Layout {
    fn new([t, h, w]: [i32; 3]) -> Result<Self> {
        ensure!(
            t == 1
                && h > 0
                && w > 0
                && h % 2 == 0
                && w % 2 == 0
                && h as usize <= MAX_POS
                && w as usize <= MAX_POS
                && i64::from(h) * i64::from(w) <= 4096,
            "invalid vision grid"
        );
        let n = h * w;
        let mut tokens = Vec::with_capacity(n as usize);
        let mut inv = vec![0i32; (n / 4) as usize];
        let mut ids = Vec::with_capacity(n as usize);
        let mut cos = Vec::with_capacity((n * HD) as usize);
        let mut sin = Vec::with_capacity((n * HD) as usize);
        let mut group = 0i32;
        for wy in (0..h / 2).step_by(4) {
            for wx in (0..w / 2).step_by(4) {
                for y in wy..(wy + 4).min(h / 2) {
                    for x in wx..(wx + 4).min(w / 2) {
                        let i = y * (w / 2) + x;
                        inv[i as usize] = (tokens.len() / 4) as i32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                tokens.push(i * 4 + dy * 2 + dx);
                                ids.push(group);
                                for _ in 0..2 {
                                    for p in [2 * y + dy, 2 * x + dx] {
                                        let off = p as usize * 160;
                                        for pair in ROPE[off..off + 160].chunks_exact(8) {
                                            cos.push(f32::from_le_bytes(pair[..4].try_into()?));
                                            sin.push(f32::from_le_bytes(pair[4..].try_into()?));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                group += 1;
            }
        }
        let ids = Array::from_slice(&ids, &[n]);
        let mask = ids.reshape(&[n, 1])?.eq(ids.reshape(&[1, n])?)?;
        Ok(Self {
            tokens: Array::from_slice(&tokens, &[n]),
            inverse: Array::from_slice(&inv, &[n / 4]),
            cos: Array::from_slice(&cos, &[1, 1, n, HD]),
            sin: Array::from_slice(&sin, &[1, 1, n, HD]),
            mask,
        })
    }
}
fn rotate(x: &Array, c: &Array, s: &Array) -> Result<Array> {
    let f = x.as_dtype(Dtype::Float32)?;
    let half = ops::concatenate(
        &[
            f.try_index((.., .., .., HD / 2..))?.negative()?,
            f.try_index((.., .., .., ..HD / 2))?,
        ],
        -1,
    )?;
    Ok(f.multiply(c)?.add(half.multiply(s)?)?.as_dtype(x.dtype())?)
}
struct Block {
    n1: Array,
    n2: Array,
    qkv: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Block {
    fn load(w: &mut Weights, i: usize) -> Result<Self> {
        let p = format!("vision.blocks.{i}");
        Ok(Self {
            n1: take(w, &format!("{p}.norm1.weight"), &[DIM])?,
            n2: take(w, &format!("{p}.norm2.weight"), &[DIM])?,
            qkv: Linear::load(w, &format!("{p}.attn.qkv"), DIM, 3 * DIM, true)?,
            out: Linear::load(w, &format!("{p}.attn.proj"), DIM, DIM, true)?,
            gate: Linear::load(w, &format!("{p}.mlp.gate_proj"), DIM, 3456, true)?,
            up: Linear::load(w, &format!("{p}.mlp.up_proj"), DIM, 3456, true)?,
            down: Linear::load(w, &format!("{p}.mlp.down_proj"), 3456, DIM, true)?,
        })
    }
    fn forward(&self, x: &Array, l: &Layout, full: bool) -> Result<Array> {
        let n = x.shape()[0];
        let a = fast::rms_norm(x, Some(&self.n1), 1e-6)?;
        let qkv = self
            .qkv
            .forward(&a)?
            .reshape(&[n, 3, HEADS, HD])?
            .transpose_axes(&[1, 2, 0, 3])?;
        let q = rotate(&qkv.try_index((0..1, .., .., ..))?, &l.cos, &l.sin)?;
        let k = rotate(&qkv.try_index((1..2, .., .., ..))?, &l.cos, &l.sin)?;
        let v = qkv.try_index((2..3, .., .., ..))?;
        let mask = if full {
            None
        } else {
            Some(fast::ScaledDotProductAttentionMask::Array(&l.mask))
        };
        let a = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            (HD as f64).powf(-0.5) as f32,
            mask,
            None,
        )?
        .try_index(0)?
        .transpose_axes(&[1, 0, 2])?
        .reshape(&[n, DIM])?;
        let h = x.add(self.out.forward(&a)?)?;
        let a = fast::rms_norm(&h, Some(&self.n2), 1e-6)?;
        let f = nn::silu(self.gate.forward(&a)?)?.multiply(self.up.forward(&a)?)?;
        Ok(h.add(self.down.forward(&f)?)?)
    }
}
pub struct Vision {
    patch: Array,
    blocks: Vec<Block>,
    merge_norm: Array,
    merge0: Linear,
    merge2: Linear,
    proj0: Linear,
    proj2: Linear,
}
impl Vision {
    pub fn load(path: &Path) -> Result<Self> {
        let mut w = Array::load_safetensors(path)?;
        let patch = take(
            &mut w,
            "vision.patch_embed.proj.weight",
            &[DIM, 3, 2, 14, 14],
        )?
        .reshape(&[DIM, PATCH_WIDTH])?;
        let blocks = (0..32)
            .map(|i| Block::load(&mut w, i))
            .collect::<Result<_>>()?;
        let m = Self {
            patch,
            blocks,
            merge_norm: take(&mut w, "vision.merger.ln_q.weight", &[DIM])?,
            merge0: Linear::load(&mut w, "vision.merger.mlp.0", MERGED, MERGED, true)?,
            merge2: Linear::load(&mut w, "vision.merger.mlp.2", MERGED, 8192, true)?,
            proj0: Linear::load(&mut w, "linear_proj.0", 8192, 2048, true)?,
            proj2: Linear::load(&mut w, "linear_proj.2", 2048, 2048, true)?,
        };
        ensure!(w.is_empty(), "unused vision weights");
        Ok(m)
    }
    pub fn forward(&self, patches: &Array, grid: [i32; 3]) -> Result<Array> {
        let l = Layout::new(grid)?;
        ensure!(
            patches.shape() == [grid[1] * grid[2], PATCH_WIDTH],
            "invalid patch shape"
        );
        let mut x = patches
            .as_dtype(Dtype::Bfloat16)?
            .matmul(self.patch.transpose()?)?
            .take_axis(&l.tokens, 0)?;
        for (i, b) in self.blocks.iter().enumerate() {
            x = b.forward(&x, &l, [7, 15, 23, 31].contains(&i))?;
            x.eval()?;
        }
        x = fast::rms_norm(&x, Some(&self.merge_norm), 1e-6)?.reshape(&[-1, MERGED])?;
        x = self
            .merge2
            .forward(&nn::gelu(self.merge0.forward(&x)?)?)?
            .take_axis(&l.inverse, 0)?;
        x = self.proj2.forward(&nn::gelu(self.proj0.forward(&x)?)?)?;
        l2(&x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn window_permutation() -> Result<()> {
        let l = Layout::new([1, 10, 12])?;
        let tokens = l.tokens.try_as_slice::<i32>()?;
        let inv = l.inverse.try_as_slice::<i32>()?;
        assert_eq!(&tokens[..16], &(0..16).collect::<Vec<_>>());
        assert_eq!(&tokens[16..20], &[24, 25, 26, 27]);
        for (i, j) in inv.iter().enumerate() {
            assert_eq!(tokens[*j as usize * 4], i as i32 * 4);
        }
        assert!(Layout::new([1, 9, 12]).is_err());
        Ok(())
    }
    #[test]
    fn patch_order() -> Result<()> {
        let im = image::RgbImage::from_fn(28, 28, |x, y| image::Rgb([x as u8, y as u8, 128]));
        let (p, g) = pack_patches(&im)?;
        assert_eq!(g, [1, 2, 2]);
        assert_eq!(p.shape(), [4, 1176]);
        let a = p.try_as_slice::<f32>()?;
        assert_eq!(&a[..196], &a[196..392]);
        assert_eq!(a[1176], (14f32 / 255. - 0.48145466) / 0.26862954);
        assert_eq!(a[2 * 1176], a[0]);
        assert_eq!(a[2 * 1176 + 392], (14f32 / 255. - 0.4578275) / 0.26130258);
        Ok(())
    }
}
