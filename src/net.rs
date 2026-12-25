//! The neural net. Input is a position, output is every player's odds of
//! winning. It never sees a move, only the position a move leads to.
//!
//! Each player's facts (`features.rs`) go through the same weights:
//! INPUTS to H1, then H1 plus the sum of everyone else's H1 to H2, then one
//! score. A softmax over the table turns scores into odds.
//!
//! A model file is three u64s (weight count, games trained, rules id), the
//! weights of the haggling net (`haggle.rs`), then the main ones, all little
//! endian f32.

use crate::features::{Active, Board, Dues, GROUP_MOST, Part, EXTRA, Features, INPUTS, OTHER, SCALARS, extras, group_facts, numbers, place};
use crate::haggle::Haggler;
use crate::rules::{GROUPS, Rules};
use crate::rng::Rng;
use crate::state::{MAXP, State};
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const H1: usize = 32;
pub const H2: usize = 32;
const W1: usize = 0;
const W2: usize = INPUTS * H1;
const B2: usize = W2 + 2 * H1 * H2;
const W3: usize = B2 + H2;
pub const PARAMS: usize = W3 + H2;

/// Win odds for every player. One shared tower per player, which also sees the
/// sum of the other players, then a softmax across the table.
#[derive(Clone)]
pub struct Net {
    pub w: Vec<f32>,
    gap: Vec<f32>,
    /// `gap` and the rest weights with rows and columns flipped, for learning.
    back: Vec<f32>,
    /// Different after every change to the weights.
    stamp: u64,
    pub haggler: Haggler,
    /// Who it's playing against, if it knows: its own seat, and the net in the
    /// others. Then it trades on what they really think a deal is worth.
    pub rival: Option<(usize, Arc<Net>)>,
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

/// y += sum of a * row. A multiply-add takes 4 cycles but several can overlap, so
/// odd and even rows go in separate sums that don't wait on each other.
#[inline(always)]
fn mix<const N: usize>(y: &mut [f32; N], n: usize, w: &[f32], pick: impl Fn(usize) -> (usize, f32)) {
    let rows = w.as_chunks::<N>().0;
    let (mut even, mut odd) = (*y, [0.0f32; N]);
    for k in 0..n / 2 {
        let ((a, x), (b, z)) = (pick(2 * k), pick(2 * k + 1));
        let (a, b) = (&rows[a], &rows[b]);
        for j in 0..N {
            even[j] = a[j].mul_add(x, even[j]);
        }
        for j in 0..N {
            odd[j] = b[j].mul_add(z, odd[j]);
        }
    }
    if n % 2 == 1 {
        let (a, x) = pick(n - 1);
        for j in 0..N {
            even[j] = rows[a][j].mul_add(x, even[j]);
        }
    }
    *y = std::array::from_fn(|j| even[j] + odd[j]);
}

#[inline(always)]
fn dot<const N: usize>(a: &[f32; N], b: &[f32; N]) -> f32 {
    let mut l = [0.0f32; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for j in 0..8 {
            l[j] = a[j].mul_add(b[j], l[j]);
        }
    }
    l.iter().sum()
}

/// y + sum of x * row, for a whole layer. Kept out of line: inlined into a bigger
/// function, the compiler uses half width vectors and it runs 2 to 3 times slower.
/// Odd and even rows go in separate sums, so they don't wait on each other.
#[inline(never)]
fn layer<const K: usize, const N: usize>(y: &[f32; N], x: &[f32; K], w: &[f32]) -> [f32; N] {
    let rows: &[[f32; N]; K] = w.as_chunks::<N>().0.try_into().unwrap();
    let (mut even, mut odd) = (*y, [0.0f32; N]);
    for (r, x) in rows.as_chunks::<2>().0.iter().zip(x.as_chunks::<2>().0) {
        for j in 0..N {
            even[j] = r[0][j].mul_add(x[0], even[j]);
        }
        for j in 0..N {
            odd[j] = r[1][j].mul_add(x[1], odd[j]);
        }
    }
    std::array::from_fn(|j| even[j] + odd[j])
}

fn add<const N: usize>(y: &mut [f32; N], x: &[f32]) {
    let x: &[f32; N] = x.try_into().unwrap();
    for j in 0..N {
        y[j] += x[j];
    }
}

/// The first layer's sums for the last position, by color group. Only groups
/// that changed get added up again. That's most of the work, since a player
/// thinks about dozens of positions that are nearly the same.
pub struct Memory {
    /// Which weights and which rules this is for.
    of: (u64, u64, usize),
    board: Board,
    /// Each group the ways it's been lately. Players mostly weigh a few changes
    /// against each other, so the same ones keep coming back.
    ways: Box<[[Way; WAYS]; GROUPS]>,
    /// Which way each group is now.
    now: [u8; GROUPS],
    sums: [[f32; H1]; MAXP],
    /// Answers to whole positions. Players often come back to one, like when
    /// they hold after a move or a deal falls through.
    seen: Box<[(u64, [f32; MAXP]); SEEN]>,
}

const SEEN: usize = 1024;
const WAYS: usize = 32;

/// One group with certain owners, houses and mortgages, and what follows from it.
#[derive(Clone, Copy)]
struct Way {
    /// All of those, packed. Zero is empty.
    key: u64,
    sums: [[f32; H1]; MAXP],
    /// Who has a deed in it, one bit each.
    holds: u8,
    part: Part,
    dues: Dues,
}

impl Way {
    const NONE: Way = Way { key: 0, sums: [[0.0; H1]; MAXP], holds: 0, part: Part::NONE, dues: [0.0; GROUP_MOST] };

    fn key(r: &Rules, s: &State, g: usize) -> u64 {
        r.groups[g].iter().fold(1, |k, &sp| k << 12 | (s.owner[sp] as u64) << 4 | (s.level[sp] as u64) << 1 | s.mort[sp] as u64)
    }
}

impl Memory {
    fn reset(&mut self, of: (u64, u64, usize)) {
        self.of = of;
        self.board = Board::default();
        self.now = [0; GROUPS];
        self.sums = [[0.0; H1]; MAXP];
        self.seen.fill((0, [0.0; MAXP]));
        self.ways.iter_mut().flatten().for_each(|w| (w.key, w.holds) = (0, 0));
        self.ways.iter_mut().for_each(|w| w[0].sums = [[0.0; H1]; MAXP]);
    }

    pub fn is_for(&self, net: &Net, r: &Rules) -> bool {
        self.of == net.with(r)
    }
}

impl Default for Memory {
    fn default() -> Self {
        Memory { of: (0, 0, 0), board: Board::default(), ways: Box::new([[Way::NONE; WAYS]; GROUPS]), now: [0; GROUPS], sums: [[0.0; H1]; MAXP], seen: Box::new([(0, [0.0; MAXP]); SEEN]) }
    }
}

/// g += x * d, one row for each x.
#[inline(never)]
fn outer(g: &mut [f32], x: &[f32; H1], d: &[f32; H2]) {
    let rows: &mut [[f32; H2]; H1] = g.as_chunks_mut::<H2>().0.try_into().unwrap();
    for (g, &x) in rows.iter_mut().zip(x) {
        if x != 0.0 {
            for j in 0..H2 {
                g[j] = d[j].mul_add(x, g[j]);
            }
        }
    }
}

/// `outer` for the first layer, where only the active inputs have a row.
#[inline(never)]
fn spread_rows(g: &mut [f32], a: &Active, d: &[f32; H1]) {
    let rows = g.as_chunks_mut::<H1>().0;
    for (&at, &x) in a.at[..a.n].iter().zip(&a.val[..a.n]) {
        let g = &mut rows[at as usize];
        for j in 0..H1 {
            g[j] = d[j].mul_add(x, g[j]);
        }
    }
}

#[inline(never)]
fn relu_dot(h: &mut [f32; H2], out: &[f32; H2]) -> f32 {
    for x in h.iter_mut() {
        *x = x.max(0.0);
    }
    dot(h, out)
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
        let mut net = Net { w, gap: vec![], back: vec![0.0; 2 * H1 * H2], stamp: 0, haggler: Haggler::new(&mut rng), rival: None, games: 0, rules: 0 };
        net.refresh();
        net
    }

    /// The same net in seat `me`, knowing everyone else is `them`.
    pub fn against(&self, me: usize, them: &Arc<Net>) -> Arc<Net> {
        Arc::new(Net { rival: Some((me, them.clone())), ..self.clone() })
    }

    #[inline(never)]
    fn first(&self, a: &Active) -> [f32; H1] {
        let mut h = [0.0; H1];
        mix(&mut h, a.n, &self.w[..W2], |k| (a.at[k] as usize, a.val[k]));
        for x in &mut h {
            *x = x.max(0.0);
        }
        h
    }

    fn with(&self, r: &Rules) -> (u64, u64, usize) {
        (self.stamp, r.id, r.board.as_ptr() as usize)
    }

    fn row(&self, at: usize) -> &[f32] {
        &self.w[at * H1..(at + 1) * H1]
    }

    /// Win odds for every seat. Same answer as `forward` on the same position.
    pub fn odds(&self, r: &Rules, s: &State, m: &mut Memory) -> [f32; MAXP] {
        let of = self.with(r);
        if m.of != of {
            m.reset(of);
        }
        let key = s.key();
        let slot = key as usize % SEEN;
        if m.seen[slot].0 == key {
            return m.seen[slot].1;
        }
        // Players who had something in a group that changed, or do now.
        let mut stale = 0u8;
        let Memory { board, ways, now, .. } = m;
        let new = board.update_with(r, s, |g| {
            let key = Way::key(r, s, g);
            let i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as usize;
            stale |= ways[g][now[g] as usize].holds;
            now[g] = i as u8;
            let way = &mut ways[g][i];
            if way.key != key {
                (way.part, way.dues) = Board::part(r, s, g);
                (way.key, way.holds, way.sums) = (key, 0, [[0.0; H1]; MAXP]);
                let Way { sums, holds, .. } = way;
                group_facts(r, s, g, |p, at| {
                    *holds |= 1 << p;
                    add(&mut sums[p], self.row(at));
                });
            }
            stale |= way.holds;
            (way.part, way.dues)
        });
        if new != 0 {
            for p in (0..MAXP).filter(|p| stale >> p & 1 == 1) {
                let mut sum = [0.0; H1];
                for (ways, &i) in m.ways.iter().zip(&m.now) {
                    // Zeros for whoever has nothing there. Adding them beats checking.
                    add(&mut sum, &ways[i as usize].sums[p]);
                }
                m.sums[p] = sum;
            }
        }
        let mut x = [[0.0; SCALARS]; MAXP];
        numbers(r, s, &m.board, &mut x);
        let extra = extras(r, s, &m.board);
        let mut h1 = [[0.0f32; H1]; MAXP];
        let mut sum = [0.0f32; H1];
        for p in s.players() {
            let mut h = layer(&m.sums[p], &x[p], &self.w[..SCALARS * H1]);
            add(&mut h, self.row(place(s, p)));
            if let Some(e) = &extra {
                h = layer::<EXTRA, H1>(&h, &e[p], &self.w[OTHER * H1..(OTHER + EXTRA) * H1]);
            }
            h1[p] = h.map(|x| x.max(0.0));
            add(&mut sum, &h1[p]);
        }
        // own*h + rest*(sum - h) is (own - rest)*h + rest*sum, so the second
        // term is shared by the whole table.
        let base = layer(self.w[B2..W3].try_into().unwrap(), &sum, &self.w[W2 + H1 * H2..B2]);
        let out: &[f32; H2] = self.w[W3..].try_into().unwrap();
        let mut z = [f32::NEG_INFINITY; MAXP];
        for p in s.players() {
            z[p] = relu_dot(&mut layer(&base, &h1[p], &self.gap), out);
        }
        m.seen[slot] = (key, softmax(z));
        m.seen[slot].1
    }

    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    /// Rows of H1 weights for the GPU, with every row a deed or a group can turn
    /// on added up ahead of time: numbers, places, deeds by state, groups by
    /// count and state, then the second layer.
    pub(crate) fn pack(&self, r: &Rules) -> Vec<f32> {
        use crate::features::{GROUP, LEVEL, MORT, OWN, PER_GROUP, POS};
        let mut out = self.w[..(POS + crate::rules::SPACES) * H1].to_vec();
        let mut row = |at: &[usize]| out.extend((0..H1).map(|j| at.iter().map(|&a| self.w[a * H1 + j]).sum::<f32>()));
        for sp in 0..crate::rules::SPACES {
            for level in 0..6 {
                let at: Vec<usize> = std::iter::once(OWN + sp).chain((0..level).map(|l| LEVEL + sp * 5 + l)).collect();
                row(&at);
            }
            row(&[MORT + sp]);
        }
        for g in 0..GROUPS {
            for mine in 1..=4 {
                for how in 4..7 {
                    let at = GROUP + g * PER_GROUP;
                    row(&[at + mine - 1, at + how]);
                }
            }
        }
        let _ = r;
        out.extend(&self.gap);
        out.extend(&self.w[W2 + H1 * H2..]);
        // The dense parts again, flipped, so a unit's weights sit together.
        for block in [&self.w[..H1 * H1], &self.gap[..], &self.w[W2 + H1 * H2..B2]] {
            out.extend((0..H1).flat_map(|j| (0..H1).map(move |k| block[k * H1 + j])));
        }
        out
    }

    /// Call after changing weights, before `odds` or learning.
    pub fn refresh(&mut self) {
        let own = &self.w[W2..W2 + H1 * H2];
        let rest = &self.w[W2 + H1 * H2..B2];
        static STAMP: AtomicU64 = AtomicU64::new(1);
        self.stamp = STAMP.fetch_add(1, Ordering::Relaxed);
        self.gap.clear();
        self.gap.extend(own.iter().zip(rest).map(|(a, b)| a - b));
        for (w, out) in [&self.gap[..], rest].into_iter().zip(self.back.chunks_exact_mut(H1 * H2)) {
            for (k, row) in w.chunks_exact(H2).enumerate() {
                for (j, x) in row.iter().enumerate() {
                    out[j * H1 + k] = *x;
                }
            }
        }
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
    /// With `only`, just that seat's odds have to be right.
    /// Call `finish` on `grad` once the batch is done.
    pub fn backward(&self, f: &Features, target: &[f32; MAXP], only: Option<usize>, grad: &mut [f32]) -> f32 {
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
        let base = layer(self.w[B2..W3].try_into().unwrap(), &sum, rest);
        let mut h2 = [base; MAXP];
        let mut z = [f32::NEG_INFINITY; MAXP];
        for i in 0..MAXP {
            if f.alive[i] {
                h2[i] = layer(&base, &h1[i], &self.gap);
                z[i] = relu_dot(&mut h2[i], out);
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
            let dz = match only {
                Some(me) if i != me => (target[me] - p[me]) * p[i] / (1.0 - p[me]).max(1e-6),
                _ => p[i] - target[i],
            };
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
        // How much each first layer sum matters. Same as rows times d2, but flipped
        // weights let it run as a normal layer.
        let shared = layer(&[0.0; H1], &all, &self.back[H1 * H2..]);
        outer(rest_g, &sum, &all);
        for i in 0..MAXP {
            if !f.alive[i] {
                continue;
            }
            outer(own_g, &h1[i], &d2[i]);
            let all = layer(&shared, &d2[i], &self.back[..H1 * H2]);
            let d1 = std::array::from_fn(|k| if h1[i][k] > 0.0 { all[k] } else { 0.0 });
            spread_rows(first, &f.of[i], &d1);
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
        for x in self.haggler.w.iter().chain(&self.w) {
            f.write_all(&x.to_le_bytes())?;
        }
        f.flush()
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let mut b = vec![];
        std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut b)).map_err(|e| format!("{path}: {e}"))?;
        let mut net = Net::new(0);
        let want = 24 + 4 * (net.haggler.w.len() + PARAMS);
        if b.len() != want || b[..8] != (PARAMS as u64).to_le_bytes() {
            return Err(format!("{path}: made for a different net shape, retrain it"));
        }
        net.games = u64::from_le_bytes(b[8..16].try_into().unwrap());
        net.rules = u64::from_le_bytes(b[16..24].try_into().unwrap());
        for (x, c) in net.haggler.w.iter_mut().chain(net.w.iter_mut()).zip(b[24..].chunks_exact(4)) {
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
