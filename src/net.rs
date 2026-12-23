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

/// y += sum of a * row. Four rows a pass, so `y` is loaded and stored less.
#[inline(always)]
fn mix<const N: usize>(y: &mut [f32; N], n: usize, w: &[f32], pick: impl Fn(usize) -> (usize, f32)) {
    let row = |i: usize| -> &[f32; N] { w[i * N..i * N + N].try_into().unwrap() };
    let mut k = 0;
    while k + 4 <= n {
        let [(a, p), (b, q), (c, r), (d, s)] = [pick(k), pick(k + 1), pick(k + 2), pick(k + 3)];
        let (a, b, c, d) = (row(a), row(b), row(c), row(d));
        for j in 0..N {
            y[j] = d[j].mul_add(s, c[j].mul_add(r, b[j].mul_add(q, a[j].mul_add(p, y[j]))));
        }
        k += 4;
    }
    while k < n {
        let (a, p) = pick(k);
        let a = row(a);
        for j in 0..N {
            y[j] = a[j].mul_add(p, y[j]);
        }
        k += 1;
    }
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
        // Players side by side: their sums don't wait on each other.
        let mut h2 = [base; MAXP];
        let rows = self.gap.as_chunks::<H2>().0;
        for (k, w) in rows.as_chunks::<4>().0.iter().enumerate() {
            for i in 0..MAXP {
                if f.alive[i] {
                    let x: &[f32; 4] = h1[i][k * 4..k * 4 + 4].try_into().unwrap();
                    let y = &mut h2[i];
                    for j in 0..H2 {
                        let a = w[1][j].mul_add(x[1], w[0][j] * x[0]);
                        let b = w[3][j].mul_add(x[3], w[2][j] * x[2]);
                        y[j] += a + b;
                    }
                }
            }
        }
        for i in 0..MAXP {
            if f.alive[i] {
                let h = &h2[i];
                let mut lanes = [0.0f32; 8];
                for k in 0..H2 {
                    lanes[k % 8] += h[k].max(0.0) * out[k];
                }
                z[i] = lanes.iter().sum();
            }
        }
        softmax(z)
    }

    /// Call after changing weights, before `predict`.
    pub fn refresh(&mut self) {
        let own = &self.w[W2..W2 + H1 * H2];
        let rest = &self.w[W2 + H1 * H2..B2];
        self.gap = own.iter().zip(rest).map(|(a, b)| a - b).collect();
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
                mix(&mut h2[i], H1, &self.gap, |k| (k, h1[i][k]));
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
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Default for Adam {
    fn default() -> Self {
        Adam { m: vec![0.0; PARAMS], v: vec![0.0; PARAMS], t: 0 }
    }
}

impl Adam {
    pub fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let c1 = 1.0 - b1.powi(self.t);
        let c2 = 1.0 - b2.powi(self.t);
        for (((w, g), m), v) in w.iter_mut().zip(g).zip(&mut self.m).zip(&mut self.v) {
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            *w -= lr * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
        }
    }
}
