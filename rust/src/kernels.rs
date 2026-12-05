//! Fused Q/K normalization and rotary projection layout on Metal.
use anyhow::{Result, ensure};
use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

pub struct Kernels {
    qk: MetalKernel,
    packed: MetalKernel,
}
impl Kernels {
    pub fn new() -> Result<Self> {
        let options = MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        };
        Ok(Self {
            qk: MetalKernel::new(
                "ming_rust_qk_norm_rope",
                &["x", "w", "cosv", "sinv", "eps"],
                &["out"],
                include_str!("qk_norm_rope.metal"),
                options.clone(),
            )?,
            packed: MetalKernel::new(
                "ming_rust_packed_qkv",
                &["x", "qw", "kw", "cosv", "sinv", "eps"],
                &["qo", "ko", "vo"],
                include_str!("packed_qkv.metal"),
                options,
            )?,
        })
    }
    fn options(h: i32, l: i32) -> MetalKernelApplyOptions {
        MetalKernelApplyOptions {
            template_args: vec![
                ("H".into(), TemplateArg::Int(h)),
                ("L".into(), TemplateArg::Int(l)),
            ],
            ..Default::default()
        }
    }
    fn validate(w: &Array, c: &Array, s: &Array, l: i32) -> Result<()> {
        ensure!(
            w.shape() == [128]
                && w.dtype() == Dtype::Bfloat16
                && c.shape() == [l, 64]
                && s.shape() == [l, 64]
                && c.dtype() == Dtype::Float32
                && s.dtype() == Dtype::Float32,
            "invalid fused rotary inputs"
        );
        Ok(())
    }
    fn grid(b: i32, l: i32, h: i32, kinds: i32) -> Result<i32> {
        let n = i64::from(b) * i64::from(l) * i64::from(h) * 64 * i64::from(kinds);
        ensure!(n > 0 && n <= i64::from(i32::MAX), "invalid kernel launch");
        Ok(n as i32)
    }
    pub(crate) fn qk(&self, x: &Array, w: &Array, c: &Array, s: &Array) -> Result<Array> {
        ensure!(
            x.ndim() == 4 && x.shape()[3] == 128 && x.dtype() == Dtype::Bfloat16,
            "invalid Q/K projection"
        );
        let (b, l, h) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        Self::validate(w, c, s, l)?;
        let eps = Array::from_slice(&[1e-5f32], &[1]);
        let spec = MetalKernelOutput {
            shape: vec![b, h, l, 128],
            dtype: Dtype::Bfloat16,
        };
        // Each 64-thread group reads and writes exactly one 128-value head row.
        let mut out = unsafe {
            self.qk.apply(
                &[x, w, c, s, &eps],
                &[spec],
                (Self::grid(b, l, h, 1)?, 1, 1),
                (64, 1, 1),
                Self::options(h, l),
            )?
        };
        Ok(out.remove(0))
    }
    pub(crate) fn packed(
        &self,
        x: &Array,
        q: &Array,
        k: &Array,
        c: &Array,
        s: &Array,
        h: i32,
    ) -> Result<(Array, Array, Array)> {
        ensure!(
            x.ndim() == 3 && h > 0 && x.shape()[2] == 3 * h * 128 && x.dtype() == Dtype::Bfloat16,
            "invalid packed projection"
        );
        let (b, l) = (x.shape()[0], x.shape()[1]);
        Self::validate(q, c, s, l)?;
        Self::validate(k, c, s, l)?;
        let eps = Array::from_slice(&[1e-5f32], &[1]);
        let spec = MetalKernelOutput {
            shape: vec![b, h, l, 128],
            dtype: Dtype::Bfloat16,
        };
        // Independent groups write Q, K or V rows, each output element once.
        let mut out = unsafe {
            self.packed.apply(
                &[x, q, k, c, s, &eps],
                &[spec.clone(), spec.clone(), spec],
                (Self::grid(b, l, h, 3)?, 1, 1),
                (64, 1, 1),
                Self::options(h, l),
            )?
        };
        let v = out.pop().unwrap();
        let k = out.pop().unwrap();
        let q = out.pop().unwrap();
        Ok((q, k, v))
    }
}
