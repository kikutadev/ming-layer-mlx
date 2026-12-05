//! Torch CPU MT19937 seed and blocked Box-Muller layout.
//! The scalar math path is not assumed bit-identical to NumPy SIMD.
use anyhow::{Result, ensure};
use mlx_rs::Array;

struct Mt {
    state: [u32; 624],
    index: usize,
}
impl Mt {
    fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }
    fn next(&mut self) -> u32 {
        if self.index == 624 {
            for i in 0..624 {
                let x = (self.state[i] & 0x80000000) | (self.state[(i + 1) % 624] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % 624]
                    ^ (x >> 1)
                    ^ if x & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^= x >> 18;
        x
    }
    fn uniform(&mut self) -> f32 {
        (self.next() & 0xffffff) as f32 * (1.0 / 16777216.)
    }
}
fn normal_block(x: &mut [f32]) {
    for j in 0..8 {
        let r = (-2. * (1. - x[j]).ln()).sqrt();
        let theta = std::f32::consts::TAU * x[j + 8];
        x[j] = r * theta.cos();
        x[j + 8] = r * theta.sin();
    }
}
pub fn initial_noise(frames: i32, h: i32, w: i32, seed: u64) -> Result<Array> {
    ensure!(
        (2..=13).contains(&frames) && h > 0 && w > 0 && h <= 256 && w <= 256,
        "invalid noise geometry"
    );
    let n = usize::try_from(frames * 16 * h * w)?;
    let mut mt = Mt::new(seed as u32);
    let mut data = (0..n).map(|_| mt.uniform()).collect::<Vec<_>>();
    let mut chunks = data.chunks_exact_mut(16);
    for c in &mut chunks {
        normal_block(c);
    }
    if n % 16 != 0 {
        for x in &mut data[n - 16..] {
            *x = mt.uniform();
        }
        normal_block(&mut data[n - 16..]);
    }
    Ok(Array::from_slice(&data, &[frames, 16, h, w])
        .transpose_axes(&[1, 0, 2, 3])?
        .reshape(&[1, 16, frames, h, w])?)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mt_reference() {
        let mut m = Mt::new(5489);
        assert_eq!(m.next(), 3499211612);
        assert_eq!(m.next(), 581869302);
        assert_eq!(m.next(), 3890346734);
    }
}
