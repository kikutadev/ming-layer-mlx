//! Native single-frame RGBA VAE for the published Ming checkpoint.
use anyhow::{Context, Result, ensure};
use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::TryIndexOp};
use std::{collections::HashMap, path::Path};

type Weights = HashMap<String, Array>;
const SCALE: f32 = 8.0064;

fn take(w: &mut Weights, key: &str) -> Result<Array> {
    let a = w
        .remove(key)
        .with_context(|| format!("missing VAE tensor {key}"))?;
    ensure!(a.dtype() == Dtype::Bfloat16, "non-BF16 VAE tensor {key}");
    Ok(a)
}

struct Conv {
    weight: Array,
    bias: Array,
    stride: i32,
    padding: i32,
}
impl Conv {
    fn load(
        w: &mut Weights,
        key: &str,
        cin: i32,
        cout: i32,
        k: i32,
        stride: i32,
        padding: i32,
    ) -> Result<Self> {
        let a = take(w, &format!("{key}.weight"))?;
        // Only the last causal temporal tap sees the single input frame.
        let a = match a.ndim() {
            5 => a.try_index((.., .., a.shape()[2] - 1, .., ..))?,
            4 => a,
            _ => anyhow::bail!("invalid convolution rank: {key}"),
        };
        ensure!(
            a.shape() == [cout, cin, k, k],
            "invalid convolution shape {key}: {:?}",
            a.shape()
        );
        let weight = a.transpose_axes(&[0, 2, 3, 1])?;
        let bias = take(w, &format!("{key}.bias"))?;
        ensure!(bias.shape() == [cout], "invalid bias {key}");
        mlx_rs::transforms::eval([&weight, &bias])?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(ops::conv2d(
            x,
            &self.weight,
            (self.stride, self.stride),
            (self.padding, self.padding),
            None,
            None,
        )?
        .add(&self.bias)?)
    }
}

struct Norm {
    gamma: Array,
    scale: f32,
}
impl Norm {
    fn load(w: &mut Weights, key: &str, channels: i32) -> Result<Self> {
        let gamma = take(w, &format!("{key}.gamma"))?.reshape(&[-1])?;
        ensure!(gamma.shape() == [channels], "invalid gamma {key}");
        gamma.eval()?;
        Ok(Self {
            gamma,
            scale: (channels as f32).sqrt(),
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let f = x.as_dtype(Dtype::Float32)?;
        let n = f.multiply(&f)?.sum_axis(-1, true)?.sqrt()?;
        let f = f.divide(ops::maximum(&n, Array::from_f32(1e-12))?)?;
        // Preserve the reference's BF16 rounding points and operation order.
        Ok(f.as_dtype(x.dtype())?
            .multiply(Array::from_f32(self.scale).as_dtype(x.dtype())?)?
            .multiply(&self.gamma)?)
    }
}
struct Res {
    n1: Norm,
    n2: Norm,
    c1: Conv,
    c2: Conv,
    skip: Option<Conv>,
}
impl Res {
    fn load(w: &mut Weights, key: &str, cin: i32, cout: i32) -> Result<Self> {
        Ok(Self {
            n1: Norm::load(w, &format!("{key}.norm1"), cin)?,
            n2: Norm::load(w, &format!("{key}.norm2"), cout)?,
            c1: Conv::load(w, &format!("{key}.conv1"), cin, cout, 3, 1, 1)?,
            c2: Conv::load(w, &format!("{key}.conv2"), cout, cout, 3, 1, 1)?,
            skip: if cin != cout {
                Some(Conv::load(
                    w,
                    &format!("{key}.conv_shortcut"),
                    cin,
                    cout,
                    1,
                    1,
                    0,
                )?)
            } else {
                None
            },
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let h = match &self.skip {
            Some(c) => c.forward(x)?,
            None => x.clone(),
        };
        let y = self.c1.forward(&nn::silu(self.n1.forward(x)?)?)?;
        let y = self.c2.forward(&nn::silu(self.n2.forward(&y)?)?)?;
        Ok(y.add(h)?)
    }
}
struct Attention {
    norm: Norm,
    qkv: Conv,
    proj: Conv,
}
impl Attention {
    fn load(w: &mut Weights, key: &str, c: i32) -> Result<Self> {
        Ok(Self {
            norm: Norm::load(w, &format!("{key}.norm"), c)?,
            qkv: Conv::load(w, &format!("{key}.to_qkv"), c, 3 * c, 1, 1, 0)?,
            proj: Conv::load(w, &format!("{key}.proj"), c, c, 1, 1, 0)?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        let (b, h, w, c) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let qkv = self
            .qkv
            .forward(&self.norm.forward(x)?)?
            .reshape(&[b, 1, h * w, 3 * c])?;
        let q = qkv.try_index((.., .., .., ..c))?;
        let k = qkv.try_index((.., .., .., c..2 * c))?;
        let v = qkv.try_index((.., .., .., 2 * c..))?;
        let y = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            (c as f64).powf(-0.5) as f32,
            None,
            None,
        )?
        .reshape(&[b, h, w, c])?;
        Ok(self.proj.forward(&y)?.add(x)?)
    }
}
struct Mid {
    r0: Res,
    attn: Attention,
    r1: Res,
}
impl Mid {
    fn load(w: &mut Weights, key: &str, c: i32) -> Result<Self> {
        Ok(Self {
            r0: Res::load(w, &format!("{key}.resnets.0"), c, c)?,
            attn: Attention::load(w, &format!("{key}.attentions.0"), c)?,
            r1: Res::load(w, &format!("{key}.resnets.1"), c, c)?,
        })
    }
    fn forward(&self, x: &Array) -> Result<Array> {
        self.r1.forward(&self.attn.forward(&self.r0.forward(x)?)?)
    }
}
enum Down {
    Res(Box<Res>),
    Sample(Conv),
}
struct Up {
    res: Vec<Res>,
    sample: Option<Conv>,
}

pub struct Vae {
    enc_in: Conv,
    down: Vec<Down>,
    enc_mid: Mid,
    enc_norm: Norm,
    enc_out: Conv,
    quant: Conv,
    post_quant: Conv,
    dec_in: Conv,
    dec_mid: Mid,
    up: Vec<Up>,
    dec_norm: Norm,
    dec_out: Conv,
}
impl Vae {
    pub fn load(path: &Path) -> Result<Self> {
        let mut w = Array::load_safetensors(path)?;
        // Temporal resampling is bypassed on the first and only frame.
        w.retain(|k, _| !k.contains(".time_conv."));
        let enc_in = Conv::load(&mut w, "encoder.conv_in", 4, 96, 3, 1, 1)?;
        let mut down = Vec::new();
        let mut cin = 96;
        for (i, cout) in [96, 192, 384, 384].into_iter().enumerate() {
            for _ in 0..2 {
                let r = Res::load(
                    &mut w,
                    &format!("encoder.down_blocks.{}", down.len()),
                    cin,
                    cout,
                )?;
                down.push(Down::Res(Box::new(r)));
                cin = cout;
            }
            if i < 3 {
                down.push(Down::Sample(Conv::load(
                    &mut w,
                    &format!("encoder.down_blocks.{}.resample.1", i * 3 + 2),
                    cout,
                    cout,
                    3,
                    2,
                    0,
                )?));
            }
        }
        let enc_mid = Mid::load(&mut w, "encoder.mid_block", 384)?;
        let enc_norm = Norm::load(&mut w, "encoder.norm_out", 384)?;
        let enc_out = Conv::load(&mut w, "encoder.conv_out", 384, 32, 3, 1, 1)?;
        let quant = Conv::load(&mut w, "quant_conv", 32, 32, 1, 1, 0)?;
        let post_quant = Conv::load(&mut w, "post_quant_conv", 16, 16, 1, 1, 0)?;
        let dec_in = Conv::load(&mut w, "decoder.conv_in", 16, 384, 3, 1, 1)?;
        let dec_mid = Mid::load(&mut w, "decoder.mid_block", 384)?;
        let mut up = Vec::new();
        let mut cin = 384;
        for (i, cout) in [384, 384, 192, 96].into_iter().enumerate() {
            let mut res = Vec::new();
            for j in 0..3 {
                res.push(Res::load(
                    &mut w,
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    cin,
                    cout,
                )?);
                cin = cout;
            }
            let sample = if i < 3 {
                cin = cout / 2;
                Some(Conv::load(
                    &mut w,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.resample.1"),
                    cout,
                    cin,
                    3,
                    1,
                    1,
                )?)
            } else {
                None
            };
            up.push(Up { res, sample });
        }
        let dec_norm = Norm::load(&mut w, "decoder.norm_out", 96)?;
        let dec_out = Conv::load(&mut w, "decoder.conv_out", 96, 4, 3, 1, 1)?;
        ensure!(
            w.is_empty(),
            "unused spatial VAE tensors: {:?}",
            w.keys().collect::<Vec<_>>()
        );
        Ok(Self {
            enc_in,
            down,
            enc_mid,
            enc_norm,
            enc_out,
            quant,
            post_quant,
            dec_in,
            dec_mid,
            up,
            dec_norm,
            dec_out,
        })
    }
    /// Scaled latent mode, NHWC RGBA in [-1,1] to BCHW.
    pub fn encode(&self, x: &Array) -> Result<Array> {
        ensure!(
            x.ndim() == 4
                && x.shape()[0] == 1
                && x.shape()[3] == 4
                && x.shape()[1] > 0
                && x.shape()[2] > 0
                && x.shape()[1] % 8 == 0
                && x.shape()[2] % 8 == 0
                && x.dtype() == Dtype::Bfloat16,
            "expected BF16 RGBA bucket"
        );
        let mut x = self.enc_in.forward(x)?;
        for d in &self.down {
            x = match d {
                Down::Res(r) => r.forward(&x)?,
                Down::Sample(c) => c.forward(&ops::pad(
                    &x,
                    &[(0, 0), (0, 1), (0, 1), (0, 0)],
                    None,
                    None,
                )?)?,
            };
            x.eval()?;
        }
        x = self.enc_mid.forward(&x)?;
        x = self.quant.forward(
            &self
                .enc_out
                .forward(&nn::silu(self.enc_norm.forward(&x)?)?)?,
        )?;
        let mu = x.try_index((.., .., .., ..16))?;
        Ok(mu
            .multiply(Array::from_f32(SCALE).as_dtype(mu.dtype())?)?
            .transpose_axes(&[0, 3, 1, 2])?)
    }
    /// BCHW scaled latent to clipped single-frame NHWC RGBA.
    pub fn decode(&self, z: &Array) -> Result<Array> {
        ensure!(
            z.ndim() == 4
                && z.shape()[0] == 1
                && z.shape()[1] == 16
                && z.shape()[2] > 0
                && z.shape()[3] > 0,
            "expected BCHW latent"
        );
        let z = z.as_dtype(Dtype::Bfloat16)?;
        let x = z
            .divide(Array::from_f32(SCALE).as_dtype(z.dtype())?)?
            .transpose_axes(&[0, 2, 3, 1])?;
        let mut x = self
            .dec_mid
            .forward(&self.dec_in.forward(&self.post_quant.forward(&x)?)?)?;
        for up in &self.up {
            for r in &up.res {
                x = r.forward(&x)?;
                x.eval()?;
            }
            if let Some(c) = &up.sample {
                let (b, h, w, d) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
                let expanded =
                    ops::broadcast_to(x.reshape(&[b, h, 1, w, 1, d])?, &[b, h, 2, w, 2, d])?
                        .reshape(&[b, 2 * h, 2 * w, d])?;
                x = c.forward(&expanded)?;
            }
            x.eval()?;
        }
        let x = self
            .dec_out
            .forward(&nn::silu(self.dec_norm.forward(&x)?)?)?;
        Ok(ops::clip(
            x,
            (
                Array::from_f32(-1.).as_dtype(Dtype::Bfloat16)?,
                Array::from_f32(1.).as_dtype(Dtype::Bfloat16)?,
            ),
        )?)
    }
}
