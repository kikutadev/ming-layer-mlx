//! Deterministic image geometry and separable, antialiased 8-bit resampling.
use anyhow::{Result, ensure};
use image::{RgbImage, RgbaImage};

#[derive(Clone, Copy)]
enum Filter {
    Linear,
    Cubic,
}
impl Filter {
    fn support(self) -> f64 {
        match self {
            Self::Linear => 1.,
            Self::Cubic => 2.,
        }
    }
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Self::Linear => (1. - x).max(0.),
            Self::Cubic => {
                if x < 1. {
                    ((1.5 * x - 2.5) * x) * x + 1.
                } else if x < 2. {
                    ((-0.5 * x + 2.5) * x - 4.) * x + 2.
                } else {
                    0.
                }
            }
        }
    }
}
fn coefficients(src: usize, dst: usize, filter: Filter) -> Vec<(usize, Vec<i32>)> {
    let scale = src as f64 / dst as f64;
    let fscale = scale.max(1.);
    let support = filter.support() * fscale;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as isize).max(0) as usize;
            let hi = ((center + support + 0.5) as usize).min(src);
            let mut weights = (lo..hi)
                .map(|j| filter.weight((j as f64 - center + 0.5) / fscale))
                .collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            if sum != 0. {
                for w in &mut weights {
                    *w /= sum;
                }
            }
            (
                lo,
                weights
                    .iter()
                    .map(|w| (w * 4194304.).round() as i32)
                    .collect(),
            )
        })
        .collect()
}
fn resize(
    data: &[u8],
    w: usize,
    h: usize,
    ow: usize,
    oh: usize,
    c: usize,
    filter: Filter,
) -> Vec<u8> {
    let mut tmp = vec![0; ow * h * c];
    if w == ow {
        tmp.copy_from_slice(data);
    } else {
        let co = coefficients(w, ow, filter);
        for y in 0..h {
            for (x, (lo, weights)) in co.iter().enumerate() {
                for ch in 0..c {
                    let mut s = 1i64 << 21;
                    for (j, k) in weights.iter().enumerate() {
                        s += i64::from(data[(y * w + lo + j) * c + ch]) * i64::from(*k);
                    }
                    tmp[(y * ow + x) * c + ch] = (s >> 22).clamp(0, 255) as u8;
                }
            }
        }
    }
    if h == oh {
        return tmp;
    }
    let co = coefficients(h, oh, filter);
    let mut out = vec![0; ow * oh * c];
    for (y, (lo, weights)) in co.iter().enumerate() {
        for x in 0..ow * c {
            let mut s = 1i64 << 21;
            for (j, k) in weights.iter().enumerate() {
                s += i64::from(tmp[(lo + j) * ow * c + x]) * i64::from(*k);
            }
            out[y * ow * c + x] = (s >> 22).clamp(0, 255) as u8;
        }
    }
    out
}
fn smart(h: u32, w: u32, min: u32, max: u32) -> Result<(u32, u32)> {
    ensure!(
        h.min(w) >= 28 && f64::from(h.max(w)) / f64::from(h.min(w)) <= 200.,
        "invalid vision aspect ratio"
    );
    let (h, w) = (f64::from(h), f64::from(w));
    let (mut hh, mut ww) = (
        (h / 28.).round_ties_even() * 28.,
        (w / 28.).round_ties_even() * 28.,
    );
    if hh * ww > f64::from(max) {
        let b = (h * w / f64::from(max)).sqrt();
        hh = (h / b / 28.).floor() * 28.;
        ww = (w / b / 28.).floor() * 28.;
    } else if hh * ww < f64::from(min) {
        let b = (f64::from(min) / (h * w)).sqrt();
        hh = (h * b / 28.).ceil() * 28.;
        ww = (w * b / 28.).ceil() * 28.;
    }
    ensure!(hh >= 28. && ww >= 28., "invalid resized geometry");
    Ok((hh as u32, ww as u32))
}
fn rgb_resize(im: &RgbImage, w: u32, h: u32) -> Result<RgbImage> {
    RgbImage::from_raw(
        w,
        h,
        resize(
            im.as_raw(),
            im.width() as usize,
            im.height() as usize,
            w as usize,
            h as usize,
            3,
            Filter::Cubic,
        ),
    )
    .ok_or_else(|| anyhow::anyhow!("invalid RGB resize"))
}
pub fn vision_image(im: &RgbImage) -> Result<RgbImage> {
    let (h, w) = smart(im.height(), im.width(), 4 * 784, 1024 * 784)?;
    let im = rgb_resize(im, w, h)?;
    let (h, w) = smart(im.height(), im.width(), 451584, 451584)?;
    rgb_resize(&im, w, h)
}
pub fn bucket(h: u32, w: u32, resolution: u32) -> Result<(u32, u32)> {
    ensure!(h > 0 && w > 0, "empty source");
    let all: serde_json::Value = serde_json::from_str(include_str!("../../configs/buckets.json"))?;
    let table = all
        .get(resolution.to_string())
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("unsupported resolution"))?;
    let ratio = f64::from(h) / f64::from(w);
    let mut best = None;
    for (key, value) in table {
        let d = (key.parse::<f64>()? - ratio).abs();
        if best.as_ref().is_none_or(|(old, _)| d < *old) {
            best = Some((d, serde_json::from_value::<[u32; 2]>(value.clone())?));
        }
    }
    let [h, w] = best.ok_or_else(|| anyhow::anyhow!("empty bucket table"))?.1;
    Ok((h, w))
}
pub fn reference_image(im: &RgbaImage, w: u32, h: u32) -> Result<RgbaImage> {
    if im.dimensions() == (w, h) {
        return Ok(im.clone());
    }
    // Resample premultiplied color, not straight RGB in transparent pixels.
    let mut data = im.as_raw().clone();
    for p in data.chunks_exact_mut(4) {
        for c in 0..3 {
            p[c] = ((u32::from(p[c]) * u32::from(p[3]) + 127) / 255) as u8;
        }
    }
    let mut data = resize(
        &data,
        im.width() as usize,
        im.height() as usize,
        w as usize,
        h as usize,
        4,
        Filter::Linear,
    );
    for p in data.chunks_exact_mut(4) {
        if p[3] != 0 && p[3] != 255 {
            for c in 0..3 {
                p[c] = (u32::from(p[c]) * 255 / u32::from(p[3])).min(255) as u8;
            }
        }
    }
    RgbaImage::from_raw(w, h, data).ok_or_else(|| anyhow::anyhow!("invalid RGBA resize"))
}
