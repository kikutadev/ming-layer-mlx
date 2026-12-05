use anyhow::{Context, Result, ensure};
use image::RgbaImage;
use mlx_rs::{Array, Dtype};
pub fn rgba(y: &Array) -> Result<RgbaImage> {
    ensure!(
        y.ndim() == 4 && y.shape()[0] == 1 && y.shape()[3] == 4,
        "invalid RGBA shape"
    );
    let (h, w) = (y.shape()[1] as u32, y.shape()[2] as u32);
    let a = y.as_dtype(Dtype::Float32)?.contiguous()?;
    let data = a.try_as_slice::<f32>()?;
    ensure!(
        data.iter().all(|x| x.is_finite()),
        "non-finite decoded layer"
    );
    let bytes = data
        .iter()
        .map(|x| ((x * 0.5 + 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8)
        .collect();
    RgbaImage::from_raw(w, h, bytes).context("invalid RGBA buffer")
}
fn div255(v: u32) -> u32 {
    ((v >> 8) + v) >> 8
}
/// Fixed-point straight-alpha source-over, matching Pillow's integer rounding.
pub fn composite(dst: &mut RgbaImage, src: &RgbaImage) {
    for (d, s) in dst.pixels_mut().zip(src.pixels()) {
        let a = u32::from(s[3]);
        if a == 0 {
            continue;
        }
        let da = u32::from(d[3]);
        let blend = da * (255 - a);
        let outa = a * 255 + blend;
        let c1 = a * 255 * 255 * 128 / outa;
        let c2 = 255 * 128 - c1;
        for i in 0..3 {
            let t = u32::from(s[i]) * c1 + u32::from(d[i]) * c2;
            d[i] = (div255(t + (0x80 << 7)) >> 7) as u8;
        }
        d[3] = div255(outa + 0x80) as u8;
    }
}
