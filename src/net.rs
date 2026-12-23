//! The neural net. Input is a position, output is every player's odds of
//! winning. It never sees a move, only the position a move leads to.
//!
//! Each player's facts (`features.rs`) go through the same weights:
//! INPUTS to H1, then H1 plus the sum of everyone else's H1 to H2, then one
//! score. A softmax over the table turns scores into odds.
//!
//! A model file is three u64s (weight count, games trained, rules id), the
//! haggling styles, then the weights, all little endian f32.

use crate::features::{Active, Features, INPUTS};
use crate::rng::Rng;
use crate::state::MAXP;
use std::io::{Read, Write};

pub const H1: usize = 32;
pub const H2: usize = 32;
const W1: usize = 0;
const W2: usize = INPUTS * H1;
const B2: usize = W2 + 2 * H1 * H2;
const W3: usize = B2 + H2;
pub const PARAMS: usize = W3 + H2;

pub const STYLES: usize = 5;
/// Share of a deal's joint gain a player opens with, and the least it settles for.
pub const OPEN: [f32; STYLES] = [0.5, 0.6, 0.7, 0.8, 0.9];
pub const HOLD: [f32; STYLES] = [0.05, 0.2, 0.35, 0.5, 0.65];

/// Win odds for every player. One shared tower per player, which also sees the
/// sum of the other players, then a softmax across the table.
#[derive(Clone)]
pub struct Net {
    pub w: Vec<f32>,
    gap: Vec<f32>,
    /// How often each haggling style is played, shaped by who wins with it.
    pub styles: [f32; STYLES * STYLES],
    pub games: u64,
    /// `Rules::id` it was last trained on.
    pub rules: u64,
}

pub struct Cache {
    h1: [[f32; H1]; MAXP],
    ctx: [[f32; 2 * H1]; MAXP],
    h2: [[f32; H2]; MAXP],
    pub p: [f32; MAXP],
}

fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = x.mul_add(a, *y);
    }
}

/// y += sum of a * row. The sums stay in registers for the whole pass.
#[inline(always)]
fn mix<const N: usize>(y: &mut [f32; N], n: usize, w: &[f32], pick: impl Fn(usize) -> (usize, f32)) {
    let rows = w.as_chunks::<N>().0;
    let mut sum = *y;
    for k in 0..n {
        let (at, x) = pick(k);
        let row = &rows[at];
        for j in 0..N {
            sum[j] = row[j].mul_add(x, sum[j]);
        }
    }
    *y = sum;
}

#[inline(always)]
fn dot<const N: usize>(a: &[f32; N], b: &[f32; N]) -> f32 {
    let mut l = [0.0f32; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for j in 0..16 {
            l[j] = a[j].mul_add(b[j], l[j]);
        }
    }
    let mut m = [0.0f32; 4];
    for j in 0..16 {
        m[j % 4] += l[j];
    }
    m[0] + m[1] + m[2] + m[3]
}

/// Where `h` isn't zero. About half of it is, and those rows add nothing.
#[inline(always)]
fn nonzero(h: &[f32; H1]) -> ([u8; H1], usize) {
    let mut at = [0; H1];
    let mut n = 0;
    for (k, &x) in h.iter().enumerate() {
        at[n] = k as u8;
        n += (x > 0.0) as usize;
    }
    (at, n)
}

fn softmax(mut z: [f32; MAXP]) -> [f32; MAXP] {
    let top = z.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut total = 0.0;
    for x in &mut z {
        *x = if *x == f32::NEG_INFINITY { 0.0 } else { (*x - top).exp() };
        total += *x;
    }
    z.map(|x| x / total)
}

impl Net {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut w = vec![0.0; PARAMS];
        for x in &mut w[W1..W2] {
            *x = rng.normal() * 0.08;
        }
        for x in &mut w[W2..B2] {
            *x = rng.normal() * (1.0 / H1 as f32).sqrt();
        }
        for x in &mut w[W3..] {
            *x = rng.normal() * 0.05;
        }
        let mut net = Net { w, gap: vec![], styles: [1.0 / (STYLES * STYLES) as f32; STYLES * STYLES], games: 0, rules: 0 };
        net.refresh();
        net
    }

    fn first(&self, a: &Active) -> [f32; H1] {
        let mut h = [0.0; H1];
        mix(&mut h, a.n, &self.w[..W2], |k| (a.at[k] as usize, a.val[k]));
        for x in &mut h {
            *x = x.max(0.0);
        }
        h
    }

    /// Same answer as `forward`, without keeping what backprop needs.
    /// own*h + rest*(sum - h) is (own - rest)*h + rest*sum, so the second
    /// term is shared by the whole table.
    pub fn predict(&self, f: &Features) -> [f32; MAXP] {
        let mut h1 = [[0.0f32; H1]; MAXP];
        let mut sum = [0.0f32; H1];
        for i in 0..MAXP {
            if f.alive[i] {
                h1[i] = self.first(&f.of[i]);
                for k in 0..H1 {
                    sum[k] += h1[i][k];
                }
            }
        }
        let mut base: [f32; H2] = self.w[B2..W3].try_into().unwrap();
        mix(&mut base, H1, &self.w[W2 + H1 * H2..B2], |k| (k, sum[k]));
        let out: &[f32; H2] = self.w[W3..].try_into().unwrap();
        let mut z = [f32::NEG_INFINITY; MAXP];
        for i in 0..MAXP {
            if f.alive[i] {
                let (at, n) = nonzero(&h1[i]);
                let mut h2 = base;
                mix(&mut h2, n, &self.gap, |k| (at[k] as usize, h1[i][at[k] as usize]));
                z[i] = dot(&h2.map(|x| x.max(0.0)), out);
            }
        }
        softmax(z)
    }

    /// Call after changing weights, before `predict`.
    pub fn refresh(&mut self) {
        let own = &self.w[W2..W2 + H1 * H2];
        let rest = &self.w[W2 + H1 * H2..B2];
        self.gap.clear();
        self.gap.extend(own.iter().zip(rest).map(|(a, b)| a - b));
    }

    pub fn forward(&self, f: &Features) -> Cache {
        let mut c = Cache { h1: [[0.0; H1]; MAXP], ctx: [[0.0; 2 * H1]; MAXP], h2: [[0.0; H2]; MAXP], p: [0.0; MAXP] };
        let mut sum = [0.0; H1];
        for i in 0..MAXP {
            if f.alive[i] {
                c.h1[i] = self.first(&f.of[i]);
                axpy(&mut sum, 1.0, &c.h1[i]);
            }
        }
        let mut z = [f32::NEG_INFINITY; MAXP];
        for i in 0..MAXP {
            if !f.alive[i] {
                continue;
            }
            for k in 0..H1 {
                c.ctx[i][k] = c.h1[i][k];
                c.ctx[i][H1 + k] = sum[k] - c.h1[i][k];
            }
            let mut h = [0.0; H2];
            h.copy_from_slice(&self.w[B2..W3]);
            for (k, &x) in c.ctx[i].iter().enumerate() {
                if x != 0.0 {
                    let at = W2 + k * H2;
                    axpy(&mut h, x, &self.w[at..at + H2]);
                }
            }
            let mut out = 0.0;
            for (x, w) in h.iter_mut().zip(&self.w[W3..]) {
                *x = x.max(0.0);
                out += *x * w;
            }
            c.h2[i] = h;
            z[i] = out;
        }
        c.p = softmax(z);
        c
    }

    /// Adds the cross entropy gradient for one sample. Returns the loss.
    /// Call `finish` on `grad` once the batch is done.
    pub fn backward(&self, f: &Features, target: &[f32; MAXP], grad: &mut [f32]) -> f32 {
        let mut h1 = [[0.0f32; H1]; MAXP];
        let mut sum = [0.0f32; H1];
        for i in 0..MAXP {
            if f.alive[i] {
                h1[i] = self.first(&f.of[i]);
                for k in 0..H1 {
                    sum[k] += h1[i][k];
                }
            }
        }
        let rest = &self.w[W2 + H1 * H2..B2];
        let out: &[f32; H2] = self.w[W3..].try_into().unwrap();
        let mut base: [f32; H2] = self.w[B2..W3].try_into().unwrap();
        mix(&mut base, H1, rest, |k| (k, sum[k]));
        let mut h2 = [base; MAXP];
        let mut z = [f32::NEG_INFINITY; MAXP];
        for i in 0..MAXP {
            if f.alive[i] {
                let (at, n) = nonzero(&h1[i]);
                mix(&mut h2[i], n, &self.gap, |k| (at[k] as usize, h1[i][at[k] as usize]));
                h2[i] = h2[i].map(|x| x.max(0.0));
                z[i] = dot(&h2[i], out);
            }
        }
        let p = softmax(z);
        let mut loss = 0.0;
        let mut d2 = [[0.0f32; H2]; MAXP];
        let mut all = [0.0f32; H2];
        for i in 0..MAXP {
            if !f.alive[i] {
                continue;
            }
            if target[i] > 0.0 {
                loss -= target[i] * p[i].max(1e-9).ln();
            }
            let dz = p[i] - target[i];
            for k in 0..H2 {
                grad[W3 + k] += dz * h2[i][k];
                d2[i][k] = if h2[i][k] > 0.0 { dz * out[k] } else { 0.0 };
                all[k] += d2[i][k];
            }
        }
        for k in 0..H2 {
            grad[B2 + k] += all[k];
        }
        let (first, second) = grad.split_at_mut(W2);
        let (own_g, rest_g) = second[..2 * H1 * H2].split_at_mut(H1 * H2);
        let mut shared = [0.0f32; H1];
        for k in 0..H1 {
            let at = k * H2..(k + 1) * H2;
            shared[k] = dot(rest[at.clone()].try_into().unwrap(), &all);
            let g: &mut [f32; H2] = (&mut rest_g[at]).try_into().unwrap();
            for j in 0..H2 {
                g[j] = all[j].mul_add(sum[k], g[j]);
            }
        }
        for i in 0..MAXP {
            if !f.alive[i] {
                continue;
            }
            let mut d1 = [0.0f32; H1];
            for k in 0..H1 {
                let x = h1[i][k];
                if x > 0.0 {
                    let at = k * H2..(k + 1) * H2;
                    d1[k] = shared[k] + dot(self.gap[at.clone()].try_into().unwrap(), &d2[i]);
                    let g: &mut [f32; H2] = (&mut own_g[at]).try_into().unwrap();
                    for j in 0..H2 {
                        g[j] = d2[i][j].mul_add(x, g[j]);
                    }
                }
            }
            let a = &f.of[i];
            for k in 0..a.n {
                let at = a.at[k] as usize * H1;
                let g: &mut [f32; H1] = (&mut first[at..at + H1]).try_into().unwrap();
                let v = a.val[k];
                for j in 0..H1 {
                    g[j] = d1[j].mul_add(v, g[j]);
                }
            }
        }
        loss
    }

    /// `backward` stores the "rest" gradient as sum * d2, still counting the
    /// player itself. This takes that part out, once for a whole batch.
    pub fn finish(grad: &mut [f32]) {
        let (own, rest) = grad[W2..B2].split_at_mut(H1 * H2);
        for (r, o) in rest.iter_mut().zip(own) {
            *r -= *o;
        }
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        for n in [PARAMS as u64, self.games, self.rules] {
            f.write_all(&n.to_le_bytes())?;
        }
        for x in self.styles.iter().chain(&self.w) {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let mut b = vec![];
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut b)).map_err(|e| format!("{path}: {e}"))?;
        let mut net = Net::new(0);
        let want = 24 + 4 * (net.styles.len() + PARAMS);
        if b.len() != want || b[..8] != (PARAMS as u64).to_le_bytes() {
            return Err(format!("{path}: made for a different net shape, retrain it"));
        }
        net.games = u64::from_le_bytes(b[8..16].try_into().unwrap());
        net.rules = u64::from_le_bytes(b[16..24].try_into().unwrap());
        for (x, c) in net.styles.iter_mut().chain(net.w.iter_mut()).zip(b[24..].chunks_exact(4)) {
            *x = f32::from_le_bytes(c.try_into().unwrap());
        }
        net.refresh();
        Ok(net)
    }
}

pub struct Adam {
    pub(crate) m: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) t: i32,
}

impl Adam {
    pub fn new(n: usize) -> Self {
        Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }

    pub fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        adam_step(self.t, w, g, &mut self.m, &mut self.v, lr);
    }
}

/// The `t`th update, for all the weights or any part of them.
pub(crate) fn adam_step(t: i32, w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32) {
    let (b1, b2) = (0.9f32, 0.999f32);
    let c1 = 1.0 - b1.powi(t);
    let c2 = 1.0 - b2.powi(t);
    for (((w, g), m), v) in w.iter_mut().zip(g).zip(m).zip(v) {
        *m = b1 * *m + (1.0 - b1) * g;
        *v = b2 * *v + (1.0 - b2) * g * g;
        *w -= lr * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
    }
}
