//! Complete native BF16 DiT graph, from conditioned latents to Euler updates.
use crate::{Block, Checkpoint, D, DIM, Kernels, Schedule, norm};
use anyhow::{Result, ensure};
use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::TryIndexOp};
use std::path::{Path, PathBuf};

struct Linear {
    w: Array,
    b: Array,
}
impl Linear {
    fn load(cp: &Checkpoint, p: &str, output: i32, input: i32) -> Result<Self> {
        Ok(Self {
            w: cp.take(&format!("{p}.weight"), &[output, input])?,
            b: cp.take(&format!("{p}.bias"), &[output])?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(ops::addmm(&self.b, x, self.w.transpose()?, None, None)?)
    }
    fn materialize(&self) -> Result<()> {
        Ok(mlx_rs::transforms::eval([&self.w, &self.b])?)
    }
}
struct Layout {
    image_cos: Array,
    image_sin: Array,
    cap_cos: Array,
    cap_sin: Array,
    joint_cos: Array,
    joint_sin: Array,
    image_pad: i32,
    cap_pad: i32,
    image_rows: i32,
}
fn round32(n: i32) -> i32 {
    (32 - n % 32) % 32
}
// Canonical FP32 RoPE coefficients for the published checkpoint's position
// ranges. Generated from the reference NumPy implementation; no Python or
// runtime trigonometric library dependency, and no learned weights.
const ROPE_TABLE: &[u8; 2818048] = include_bytes!("rope_tables.bin");
const AXIS_WIDTHS: [usize; 3] = [16, 24, 24];
const AXIS_LENGTHS: [usize; 3] = [20480, 512, 512];
fn rotary(positions: &[[i32; 3]]) -> Result<(Array, Array)> {
    let mut c = Vec::with_capacity(positions.len() * 64);
    let mut s = Vec::with_capacity(positions.len() * 64);
    for p in positions {
        let mut offset = 0;
        for axis in 0..3 {
            let row = usize::try_from(p[axis])?;
            let width = AXIS_WIDTHS[axis];
            let len = AXIS_LENGTHS[axis];
            ensure!(row < len, "RoPE position exceeds checkpoint axis {axis}");
            let start = offset + row * width * 8;
            for pair in ROPE_TABLE[start..start + width * 8].chunks_exact(8) {
                c.push(f32::from_le_bytes(pair[..4].try_into()?));
                s.push(f32::from_le_bytes(pair[4..].try_into()?));
            }
            offset += len * width * 8;
        }
    }
    let shape = [i32::try_from(positions.len())?, D / 2];
    Ok((Array::from_slice(&c, &shape), Array::from_slice(&s, &shape)))
}

impl Layout {
    fn new(h: i32, w: i32, frames: i32, cap: i32) -> Result<Self> {
        ensure!(
            h > 0 && w > 0 && h % 2 == 0 && w % 2 == 0 && frames > 0 && cap > 0,
            "invalid latent geometry"
        );
        let image_rows = frames * (h / 2) * (w / 2);
        let image_pad = round32(image_rows);
        let cap_pad = round32(cap);
        let cap_pos = (1..=cap + cap_pad).map(|i| [i, 0, 0]).collect::<Vec<_>>();
        let mut img = Vec::with_capacity((image_rows + image_pad) as usize);
        for f in 0..frames {
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    img.push([cap + cap_pad + 1 + f, y, x]);
                }
            }
        }
        img.resize((image_rows + image_pad) as usize, [0, 0, 0]);
        let (image_cos, image_sin) = rotary(&img)?;
        let (cap_cos, cap_sin) = rotary(&cap_pos)?;
        let joint_cos = ops::concatenate(&[&image_cos, &cap_cos], 0)?;
        let joint_sin = ops::concatenate(&[&image_sin, &cap_sin], 0)?;
        Ok(Self {
            image_cos,
            image_sin,
            cap_cos,
            cap_sin,
            joint_cos,
            joint_sin,
            image_pad,
            cap_pad,
            image_rows,
        })
    }
}
/// Keep resident blocks or load one block at a time from the original lazy checkpoint.
enum Blocks {
    Resident(Vec<Block>),
    Streamed {
        path: PathBuf,
        prefix: &'static str,
        count: usize,
        modulation: bool,
    },
}
impl Blocks {
    fn new(
        cp: &Checkpoint,
        path: Option<&Path>,
        prefix: &'static str,
        count: usize,
        modulation: bool,
    ) -> Result<Self> {
        if let Some(path) = path {
            return Ok(Self::Streamed {
                path: path.to_owned(),
                prefix,
                count,
                modulation,
            });
        }
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            let mut b = cp.block_prefix(&format!("{prefix}.{i}"), modulation)?;
            b.fuse_ffn()?;
            b.materialize()?;
            blocks.push(b);
        }
        Ok(Self::Resident(blocks))
    }
    fn each(&self, mut f: impl FnMut(usize, &Block) -> Result<()>) -> Result<()> {
        match self {
            Self::Resident(blocks) => {
                for (i, b) in blocks.iter().enumerate() {
                    f(i, b)?;
                }
            }
            Self::Streamed {
                path,
                prefix,
                count,
                modulation,
            } => {
                for i in 0..*count {
                    let cp = Checkpoint::open(path)?;
                    let mut block = cp.block_prefix(&format!("{prefix}.{i}"), *modulation)?;
                    drop(cp);
                    block.fuse_ffn()?;
                    // Callers evaluate all outputs before releasing this block.
                    f(i, &block)?;
                    drop(block);
                }
            }
        }
        Ok(())
    }
}
pub struct Denoiser {
    image: Linear,
    image_pad: Array,
    caption: Linear,
    caption_norm: Array,
    cap_pad: Array,
    time1: Linear,
    time2: Linear,
    final_mod: Linear,
    final_out: Linear,
    noise: Blocks,
    context: Blocks,
    joint: Blocks,
    kernels: Kernels,
}
impl Denoiser {
    pub fn load(cp: &Checkpoint) -> Result<Self> {
        Self::load_inner(cp, None)
    }
    pub fn load_streamed(path: &Path) -> Result<Self> {
        let cp = Checkpoint::open(path)?;
        Self::load_inner(&cp, Some(path))
    }
    fn load_inner(cp: &Checkpoint, path: Option<&Path>) -> Result<Self> {
        let m = Self {
            image: Linear::load(cp, "x_embedder", DIM, 64)?,
            image_pad: cp.take("x_pad_token", &[1, DIM])?,
            caption: Linear::load(cp, "cap_embedder.1", DIM, 2560)?,
            caption_norm: cp.take("cap_embedder.0.weight", &[2560])?,
            cap_pad: cp.take("cap_pad_token", &[1, DIM])?,
            time1: Linear::load(cp, "t_embedder.mlp.0", 1024, 256)?,
            time2: Linear::load(cp, "t_embedder.mlp.2", 256, 1024)?,
            final_mod: Linear::load(cp, "final_layer.adaLN_modulation.1", DIM, 256)?,
            final_out: Linear::load(cp, "final_layer.linear", 64, DIM)?,
            noise: Blocks::new(cp, path, "noise_refiner", 2, true)?,
            context: Blocks::new(cp, path, "context_refiner", 2, false)?,
            joint: Blocks::new(cp, path, "layers", 30, true)?,
            kernels: Kernels::new()?,
        };
        for layer in [
            &m.image,
            &m.caption,
            &m.time1,
            &m.time2,
            &m.final_mod,
            &m.final_out,
        ] {
            layer.materialize()?;
        }
        mlx_rs::transforms::eval([&m.image_pad, &m.caption_norm, &m.cap_pad])?;
        Ok(m)
    }
    fn time(&self, t: f32) -> Result<Array> {
        let a = Array::arange::<i32, f32>(Some(0), 128, None)?;
        let freq = ops::exp(
            a.multiply(Array::from_f32(-10000f32.ln()))?
                .divide(Array::from_f32(128.))?,
        )?;
        let angle = freq.multiply(Array::from_f32(t).multiply(Array::from_f32(1000.))?)?;
        let x = ops::concatenate(&[ops::cos(&angle)?, ops::sin(&angle)?], 0)?
            .reshape(&[1, 256])?
            .as_dtype(Dtype::Bfloat16)?;
        self.time2.forward(&nn::silu(self.time1.forward(&x)?)?)
    }
    fn append_pad(x: &Array, pad: &Array, n: i32) -> Result<Array> {
        if n == 0 {
            return Ok(x.clone());
        }
        let p = ops::broadcast_to(pad.reshape(&[1, 1, DIM])?, &[x.shape()[0], n, DIM])?;
        Ok(ops::concatenate(&[x, &p], 1)?)
    }
    fn context(&self, cond: &Array, cond2: &Array, layout: &Layout, s: Schedule) -> Result<Array> {
        let c = self
            .caption
            .forward(&norm(&cond.as_dtype(Dtype::Bfloat16)?, &self.caption_norm)?)?;
        let c = ops::concatenate(&[c, cond2.as_dtype(Dtype::Bfloat16)?], 1)?;
        let mut c = Self::append_pad(&c, &self.cap_pad, layout.cap_pad)?;
        self.context.each(|_, b| {
            c = b.forward(
                &c,
                None,
                &layout.cap_cos,
                &layout.cap_sin,
                s,
                Some(&self.kernels),
            )?;
            c.eval()?;
            Ok(())
        })?;
        Ok(c)
    }
    fn image(
        &self,
        z: &Array,
        reference: &Array,
        ad: &Array,
        layout: &Layout,
        s: Schedule,
    ) -> Result<Array> {
        let sh = z.shape();
        let (f, h, w) = (sh[2], sh[3], sh[4]);
        let z = ops::concatenate(
            &[
                z.as_dtype(Dtype::Bfloat16)?,
                reference
                    .as_dtype(Dtype::Bfloat16)?
                    .reshape(&[1, 16, 1, h, w])?,
            ],
            2,
        )?;
        let z = z
            .reshape(&[1, 16, f + 1, h / 2, 2, w / 2, 2])?
            .transpose_axes(&[0, 2, 3, 5, 4, 6, 1])?
            .reshape(&[1, layout.image_rows, 64])?;
        // Preserve the reference's padded GEMM geometry before replacing pad rows.
        let z = if layout.image_pad > 0 {
            let last = z.try_index((.., layout.image_rows - 1..layout.image_rows, ..))?;
            let pad = ops::broadcast_to(last, &[1, layout.image_pad, 64])?;
            ops::concatenate(&[z, pad], 1)?
        } else {
            z
        };
        let z = self.image.forward(&z)?;
        let mut z = Self::append_pad(
            &z.try_index((.., ..layout.image_rows, ..))?,
            &self.image_pad,
            layout.image_pad,
        )?;
        self.noise.each(|_, b| {
            z = b.forward(
                &z,
                Some(ad),
                &layout.image_cos,
                &layout.image_sin,
                s,
                Some(&self.kernels),
            )?;
            z.eval()?;
            Ok(())
        })?;
        Ok(z)
    }
    fn finish(&self, u: &Array, ad: &Array, shape: &[i32]) -> Result<Array> {
        let (b, f, h, w) = (shape[0], shape[2], shape[3], shape[4]);
        let scale = self
            .final_mod
            .forward(&nn::silu(ad)?)?
            .add(Array::from_f32(1.).as_dtype(Dtype::Bfloat16)?)?
            .reshape(&[b, 1, DIM])?;
        let u = self
            .final_out
            .forward(&fast::layer_norm(u, None, None, 1e-6)?.multiply(scale)?)?;
        let n = f * (h / 2) * (w / 2);
        Ok(u.try_index((.., ..n, ..))?
            .as_dtype(Dtype::Float32)?
            .reshape(&[b, f, h / 2, w / 2, 2, 2, 16])?
            .transpose_axes(&[0, 6, 1, 2, 4, 3, 5])?
            .reshape(&[b, 16, f, h, w])?)
    }
    /// Run the complete CFG/Euler loop, using precomputed conditions and reference latent.
    /// Initial noise is supplied explicitly for cross-runtime parity.
    pub fn sample(
        &self,
        noise: &Array,
        reference: &Array,
        cond: &Array,
        cond2: &Array,
        steps: usize,
        start_update: usize,
        updates: usize,
        cfg: f32,
        s: Schedule,
        batched: bool,
        mut on_step: impl FnMut(usize, &Array) -> Result<()>,
        mut trace: impl FnMut(&str, &Array) -> Result<()>,
    ) -> Result<Array> {
        s.validate()?;
        ensure!(
            noise.ndim() == 5
                && noise.shape()[0] == 1
                && noise.shape()[1] == 16
                && noise.dtype() == Dtype::Float32,
            "invalid initial noise"
        );
        let (f, h, w) = (noise.shape()[2], noise.shape()[3], noise.shape()[4]);
        ensure!(
            (2..=13).contains(&f) && reference.shape() == [1, 16, h, w],
            "invalid reference"
        );
        ensure!(
            cond.ndim() == 3
                && cond.shape()[0] == 1
                && cond.shape()[2] == 2560
                && cond2.ndim() == 3
                && cond2.shape()[0] == 1
                && cond2.shape()[2] == DIM,
            "invalid conditions"
        );
        ensure!(cfg.is_finite() && cfg > 1., "expected full CFG");
        let sigmas = schedule_sigmas(steps)?;
        ensure!(
            start_update < updates && updates < steps,
            "invalid update range"
        );
        let layout = Layout::new(h, w, f + 1, cond.shape()[1] + cond2.shape()[1])?;
        trace("joint_cos", &layout.joint_cos)?;
        trace("joint_sin", &layout.joint_sin)?;
        let pos = self.context(cond, cond2, &layout, s)?;
        let neg = self.context(
            &Array::zeros::<f32>(cond.shape())?.as_dtype(cond.dtype())?,
            &Array::zeros::<f32>(cond2.shape())?.as_dtype(cond2.dtype())?,
            &layout,
            s,
        )?;
        trace("ctx_pos", &pos)?;
        trace("ctx_neg", &neg)?;
        let mut z = noise.clone();
        for i in start_update..updates {
            let timestep = sigmas[i] * 1000.;
            let ad = self.time(((1000.0f64 - f64::from(timestep)) / 1000.0) as f32)?;
            let img = self.image(&z, reference, &ad, &layout, s)?;
            if i == 0 {
                trace("adaln", &ad)?;
                trace("image", &img)?;
            }
            let mut branches = [
                ops::concatenate(&[&img, &pos], 1)?,
                ops::concatenate(&[&img, &neg], 1)?,
            ];
            let (p, n) = if batched {
                let ad2 = ops::concatenate(&[&ad, &ad], 0)?;
                let mut u = ops::concatenate(&branches, 0)?;
                self.joint.each(|j, b| {
                    u = b.forward(
                        &u,
                        Some(&ad2),
                        &layout.joint_cos,
                        &layout.joint_sin,
                        s,
                        Some(&self.kernels),
                    )?;
                    u.eval()?;
                    if i == 0 && (j == 0 || j == 29) {
                        trace(if j == 0 { "joint_first" } else { "joint_last" }, &u)?;
                    }
                    Ok(())
                })?;
                let out = self.finish(&u, &ad2, &[2, 16, f, h, w])?;
                (
                    out.try_index((0..1, .., .., .., ..))?,
                    out.try_index((1..2, .., .., .., ..))?,
                )
            } else {
                self.joint.each(|_, b| {
                    for u in &mut branches {
                        *u = b.forward(
                            u,
                            Some(&ad),
                            &layout.joint_cos,
                            &layout.joint_sin,
                            s,
                            Some(&self.kernels),
                        )?;
                        u.eval()?;
                    }
                    Ok(())
                })?;
                (
                    self.finish(&branches[0], &ad, noise.shape())?,
                    self.finish(&branches[1], &ad, noise.shape())?,
                )
            };
            if i == 0 {
                trace("positive", &p)?;
                trace("negative", &n)?;
            }
            let v = p.add(p.subtract(&n)?.multiply(Array::from_f32(cfg))?)?;
            z = z.add(v.multiply(Array::from_f32(sigmas[i] - sigmas[i + 1]))?)?;
            z.eval()?;
            on_step(i + 1, &z)?;
        }
        Ok(z)
    }
}
/// Static shift-6 FlowMatch Euler schedule; the terminal zero-to-zero call is skipped.
pub fn schedule_sigmas(steps: usize) -> Result<Vec<f32>> {
    ensure!((2..=100).contains(&steps), "invalid step count");
    let mut s = (0..steps)
        .map(|i| {
            let v = (1000. - i as f64 * (1000. / (steps - 1) as f64)) / 1000.;
            (6. * v / (1. + 5. * v)) as f32
        })
        .collect::<Vec<_>>();
    s[steps - 1] = 0.;
    s.push(0.);
    Ok(s)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schedule() {
        let s = schedule_sigmas(12).unwrap();
        assert_eq!(s.len(), 13);
        let expected = [
            0x3f800000, 0x3f7bcda4, 0x3f76db6e, 0x3f70f0f1, 0x3f69bd38, 0x3f60c7ce, 0x3f555555,
            0x3f46318c, 0x3f313b14, 0x3f124925, 0x3ec00000, 0, 0,
        ];
        assert_eq!(s.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), expected);
        let times = [
            0x447a0000, 0x4475e6d2, 0x44711249, 0x446b4b4b, 0x446442c9, 0x445b831f, 0x44505555,
            0x44418c63, 0x442d13b2, 0x440edb6e, 0x43bb8000, 0,
        ];
        assert_eq!(
            s[..12]
                .iter()
                .map(|x| (x * 1000.).to_bits())
                .collect::<Vec<_>>(),
            times
        );
        assert!(s.windows(2).all(|w| w[0] >= w[1]));
    }
    #[test]
    fn rotary_range() -> Result<()> {
        let (c, s) = rotary(&[[0, 0, 0], [20479, 511, 511]])?;
        assert_eq!(c.shape(), [2, 64]);
        assert_eq!(s.shape(), [2, 64]);
        assert!(rotary(&[[20480, 0, 0]]).is_err());
        assert!(rotary(&[[0, 512, 0]]).is_err());
        assert!(rotary(&[[0, 0, -1]]).is_err());
        Ok(())
    }
}
