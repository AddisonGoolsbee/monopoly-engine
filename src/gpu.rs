//! Scoring positions on the GPU. Each thread plays many games at once. A game
//! runs on its own small stack and pauses whenever it needs odds, so by the time
//! every game has paused there's a big batch to send.

use crate::net::Net;
use crate::rules::{GROUPS, Kind, Rules, SPACES};
use crate::state::{MAXP, State};
use corosensei::stack::{DefaultStack, Stack, StackPointer};
use corosensei::{Coroutine, CoroutineResult, Yielder};
use metal::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

pub type Odds = [f32; MAXP];

#[repr(C)]
#[derive(Clone, Copy)]
struct Pos {
    cash: [i32; 6],
    pot: i32,
    rolls: u32,
    at: [u8; SPACES],
    pos: [u8; 6],
    jail: [u8; 6],
    cards: [u8; 2],
    next: u8,
    np: u8,
    alive: u8,
    pad: u8,
    net: u16,
    pad2: u16,
}

impl Pos {
    fn new(s: &State, net: u16) -> Pos {
        Pos {
            cash: s.cash,
            pot: s.pot,
            rolls: s.rolls,
            at: std::array::from_fn(|i| (s.owner[i].wrapping_add(1) & 7) | s.level[i] << 3 | (s.mort[i] as u8) << 6),
            pos: s.pos,
            jail: s.jail,
            cards: s.jail_cards,
            next: s.next,
            np: s.np,
            alive: s.alive.iter().enumerate().fold(0, |m, (i, &a)| m | (a as u8) << i),
            pad: 0,
            net,
            pad2: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Space {
    kind: i32,
    group: i32,
    price: i32,
    mortgage: i32,
    house: i32,
    rent: [i32; 6],
    landing: f32,
}

#[repr(C)]
struct Table {
    space: [Space; SPACES],
    size: [i32; GROUPS],
    first: [i32; GROUPS],
    parking: i32,
    groups: i32,
    deeds: i32,
    pad: i32,
    deed: [u8; SPACES],
    slot: [u8; SPACES],
    mates: [u8; 4 * GROUPS],
}

fn table(r: &Rules) -> Table {
    let mut deed = [0; SPACES];
    r.deeds.iter().enumerate().for_each(|(i, &sp)| deed[i] = sp as u8);
    Table {
        space: std::array::from_fn(|i| {
            let b = &r.board[i];
            let kind = match b.kind {
                Kind::Street => 1,
                Kind::Rail => 2,
                Kind::Utility => 3,
                _ => 0,
            };
            Space { kind, group: if kind > 0 { b.group as i32 } else { -1 }, price: b.price, mortgage: b.mortgage, house: b.house, rent: b.rent, landing: r.landing[i] }
        }),
        size: std::array::from_fn(|g| r.groups.get(g).map_or(0, |g| g.len() as i32)),
        first: [0; GROUPS],
        parking: r.parking as i32,
        groups: r.groups.len() as i32,
        deeds: r.deeds.len() as i32,
        pad: 0,
        deed,
        slot: std::array::from_fn(|i| r.deeds.iter().position(|&d| d == i).map_or(255, |x| x as u8)),
        mates: std::array::from_fn(|i| r.groups.get(i / 4).and_then(|g| g.get(i % 4)).map_or(0, |&x| x as u8)),
    }
}

/// What a game leaves for its thread, and back.
struct Desk {
    pause: Pause,
    ins: *mut Pos,
    outs: *const Odds,
    n: usize,
    room: usize,
    nets: *const [(u64, u16)],
    seen: *mut Seen,
    top: usize,
}

thread_local! {
    static DESK: Cell<*mut Desk> = const { Cell::new(std::ptr::null_mut()) };
}

/// True inside a game that's played with `spread`.
pub fn on() -> bool {
    !DESK.get().is_null()
}

pub static ASKED: AtomicU64 = AtomicU64::new(0);
pub static PAUSES: AtomicU64 = AtomicU64::new(0);
pub static WAITED: AtomicU64 = AtomicU64::new(0);
pub static BATCHES: AtomicU64 = AtomicU64::new(0);
pub static BUSY: AtomicU64 = AtomicU64::new(0);

/// The last few answers a game got one at a time or in small batches. Those are
/// the ones that come back.
const SEEN: usize = 32;
const FEW: usize = 6;
pub struct Seen {
    keys: [u64; SEEN],
    odds: [Odds; SEEN],
    next: usize,
}

impl Default for Seen {
    fn default() -> Self {
        Seen { keys: [0; SEEN], odds: [[0.0; MAXP]; SEEN], next: 0 }
    }
}

/// Positions waiting to go in one batch. They have to be real ones: nobody has
/// won and no debt is due.
pub struct Ask {
    desk: *mut Desk,
    stamp: u64,
    which: u16,
    from: usize,
    /// Where each answer goes, and its key.
    to: Vec<(u32, u64)>,
}

impl Ask {
    pub fn new(net: &Net) -> Self {
        let desk = DESK.get();
        let stamp = net.stamp();
        let nets = unsafe { &*(*desk).nets };
        let which = nets.iter().find(|x| x.0 == stamp).expect("a net the GPU doesn't have").1;
        Ask { desk, stamp, which, from: unsafe { (*desk).n }, to: vec![] }
    }

    pub fn add(&mut self, s: &State, at: usize, out: &mut [Odds]) {
        let key = s.key() ^ self.stamp;
        unsafe {
            let d = self.desk;
            let seen = &*(*d).seen;
            if let Some(i) = seen.keys.iter().position(|&k| k == key) {
                out[at] = seen.odds[i];
                return;
            }
            if (*d).n == (*d).room {
                self.wait(out);
            }
            (*d).ins.add((*d).n).write(Pos::new(s, self.which));
            (*d).n += 1;
        }
        self.to.push((at as u32, key));
    }

    /// Lets the other games run until the answers are in.
    pub fn wait(&mut self, out: &mut [Odds]) {
        let d = self.desk;
        while !self.to.is_empty() || unsafe { (*d).n == (*d).room } {
            PAUSES.fetch_add(1, Ordering::Relaxed);
            let here = 0u8;
            unsafe {
                (*d).top = std::hint::black_box(&raw const here) as usize;
                (*(*d).pause).suspend(());
                let seen = &mut *(*d).seen;
                let few = self.to.len() <= FEW;
                for (i, (at, key)) in self.to.drain(..).enumerate() {
                    let v = *(*d).outs.add(self.from + i);
                    out[at as usize] = v;
                    if few {
                        (seen.keys[seen.next], seen.odds[seen.next]) = (key, v);
                        seen.next = (seen.next + 1) % SEEN;
                    }
                }
                self.from = (*d).n;
            }
        }
    }
}

/// A stack that starts a bit lower than the last one. Pages line up, so without
/// this every game's stack fights over the same few cache slots.
struct Shifted(DefaultStack, usize);

unsafe impl Stack for Shifted {
    fn base(&self) -> StackPointer {
        StackPointer::new(self.0.base().get() - self.1).unwrap()
    }
    fn limit(&self) -> StackPointer {
        self.0.limit()
    }
}

#[inline(always)]
fn fetch(at: usize, bytes: usize) {
    for i in 0..bytes / 128 {
        unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) at + i * 128, options(nostack, readonly, preserves_flags)) };
    }
}

type Pause = *const Yielder<(), ()>;

struct Playing<T> {
    i: usize,
    pause: Pause,
    /// Where its stack is while it waits.
    top: usize,
    seen: Box<Seen>,
    game: Coroutine<(), (), T, Shifted>,
}

struct Crew<T> {
    games: Vec<Playing<T>>,
    ins: Buffer,
    outs: Buffer,
    sent: bool,
    done: AtomicBool,
    n: usize,
}

/// One thread's batch, for the thread that talks to the GPU.
struct Job {
    ins: Buffer,
    outs: Buffer,
    n: usize,
    done: *const AtomicBool,
    who: std::thread::Thread,
}
unsafe impl Send for Job {}

/// Batches on the GPU at once.
const AIR: usize = 2;

/// Runs every game until it needs odds again. Finished ones make room for the next.
fn play<T>(c: &mut Crew<T>, done: &mut Vec<(usize, T)>, stacks: &mut Vec<Shifted>, start: &impl Fn(&mut Vec<Shifted>) -> Option<Playing<T>>, nets: &[(u64, u16)]) {
    let desk = DESK.get();
    unsafe { desk.write(Desk { pause: std::ptr::null(), ins: c.ins.contents().cast(), outs: c.outs.contents().cast(), n: 0, room: ROOM, nets, seen: std::ptr::null_mut(), top: 0 }) };
    let mut k = 0;
    while k < c.games.len() {
        if let Some(g) = c.games.get(k + AHEAD).filter(|g| g.top != 0) {
            fetch(g.top, FETCH);
        }
        let g = &mut c.games[k];
        unsafe {
            (*desk).pause = g.pause;
            (*desk).seen = &mut *g.seen;
        }
        match g.game.resume(()) {
            CoroutineResult::Yield(()) => {
                (g.pause, g.top) = unsafe { ((*desk).pause, (*desk).top) };
                k += 1;
            }
            CoroutineResult::Return(x) => {
                let g = c.games.swap_remove(k);
                done.push((g.i, x));
                stacks.push(g.game.into_stack());
                if let Some(g) = start(stacks) {
                    c.games.push(g);
                    // The one swapped into `k` still has answers waiting, so it's next.
                }
            }
        }
    }
    c.n = unsafe { (*desk).n };
}

/// Most positions in one batch.
const ROOM: usize = 1 << 15;
const AHEAD: usize = 2;
const FETCH: usize = 4096;
const STACK: usize = 256 << 10;

/// `train::spread` with games that can pause. `crews` batches a thread keeps in
/// the air, `each` games in each.
pub fn spread<T: Send>(r: &Rules, nets: &[&Net], threads: usize, crews: usize, each: usize, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let device = Device::system_default().expect("no GPU");
    let lib = device.new_library_with_source(include_str!("score.metal"), &CompileOptions::new()).unwrap();
    let pipe = device.new_compute_pipeline_state_with_function(&lib.get_function("score", None).unwrap()).unwrap();
    let shared = MTLResourceOptions::StorageModeShared;
    let t = table(r);
    let board = device.new_buffer_with_data((&raw const t).cast(), size_of::<Table>() as u64, shared);
    let w: Vec<f32> = nets.iter().flat_map(|n| n.pack(r)).collect();
    let weights = device.new_buffer_with_data(w.as_ptr().cast(), 4 * w.len() as u64, shared);
    let names: Vec<(u64, u16)> = nets.iter().enumerate().map(|(i, n)| (n.stamp(), i as u16)).collect();
    let next = AtomicUsize::new(0);
    let (line, bell) = (Mutex::new((Vec::<Job>::new(), false)), Condvar::new());
    let mut all: Vec<(usize, T)> = std::thread::scope(|sc| {
        sc.spawn(|| {
            let queue = device.new_command_queue();
            let mut air: std::collections::VecDeque<(CommandBuffer, Vec<Job>)> = Default::default();
            loop {
                let jobs = {
                    let mut l = line.lock().unwrap();
                    while l.0.is_empty() && !l.1 && air.is_empty() {
                        l = bell.wait(l).unwrap();
                    }
                    if l.0.is_empty() && l.1 && air.is_empty() {
                        return;
                    }
                    std::mem::take(&mut l.0)
                };
                objc::rc::autoreleasepool(|| {
                    if !jobs.is_empty() {
                        let b = queue.new_command_buffer();
                        let e = b.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                        e.set_compute_pipeline_state(&pipe);
                        e.set_buffer(1, Some(&weights), 0);
                        e.set_buffer(3, Some(&board), 0);
                        e.set_threadgroup_memory_length(0, 4 * 7 * 32);
                        for j in &jobs {
                            e.set_buffer(0, Some(&j.ins), 0);
                            e.set_buffer(2, Some(&j.outs), 0);
                            e.dispatch_thread_groups(MTLSize::new(j.n as u64, 1, 1), MTLSize::new(32, 1, 1));
                        }
                        e.end_encoding();
                        b.commit();
                        BATCHES.fetch_add(1, Ordering::Relaxed);
                        air.push_back((b.to_owned(), jobs));
                    }
                    if air.len() >= AIR || line.lock().unwrap().0.is_empty() {
                        let (b, jobs) = air.pop_front().unwrap();
                        b.wait_until_completed();
                        for j in jobs {
                            // Safe because the thread that owns it is waiting for this.
                            unsafe { (*j.done).store(true, Ordering::Release) };
                            j.who.unpark();
                        }
                    }
                });
            }
        });
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let desk: *mut Desk = Box::into_raw(Box::<std::mem::MaybeUninit<Desk>>::new_uninit()).cast();
                    DESK.set(desk);
                    let mut done = vec![];
                    let mut stacks: Vec<Shifted> = vec![];
                    let start = |stacks: &mut Vec<Shifted>| {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return None;
                        }
                        let stack = stacks.pop().unwrap_or_else(|| Shifted(DefaultStack::new(STACK).unwrap(), i * 37 % 128 * 128));
                        let f = &f;
                        // Safe because every game ends before `spread` returns.
                        let c = unsafe {
                            Coroutine::with_stack_unchecked(stack, move |y: &Yielder<(), ()>, ()| {
                                (*DESK.get()).pause = y;
                                f(i)
                            })
                        };
                        Some(Playing { i, pause: std::ptr::null(), top: 0, seen: Box::default(), game: c })
                    };
                    let mut crew: Vec<Crew<T>> = (0..crews)
                        .map(|_| Crew {
                            games: (0..each).map_while(|_| start(&mut stacks)).collect(),
                            ins: device.new_buffer((ROOM * size_of::<Pos>()) as u64, shared),
                            outs: device.new_buffer((ROOM * size_of::<Odds>()) as u64, shared),
                            sent: false,
                            done: AtomicBool::new(false),
                            n: 0,
                        })
                        .collect();
                    let mut live = crews;
                    while live > 0 {
                        live = 0;
                        for c in &mut crew {
                            if c.games.is_empty() {
                                continue;
                            }
                            if std::mem::take(&mut c.sent) {
                                let t = std::time::Instant::now();
                                while !c.done.swap(false, Ordering::Acquire) {
                                    std::thread::park();
                                }
                                WAITED.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            play(c, &mut done, &mut stacks, &start, &names);
                            if c.n > 0 {
                                c.sent = true;
                                ASKED.fetch_add(c.n as u64, Ordering::Relaxed);
                                let job = Job { ins: c.ins.clone(), outs: c.outs.clone(), n: c.n, done: &c.done, who: std::thread::current() };
                                line.lock().unwrap().0.push(job);
                                bell.notify_one();
                            }
                            live += !c.games.is_empty() as usize;
                        }
                    }
                    DESK.set(std::ptr::null_mut());
                    drop(unsafe { Box::from_raw(desk.cast::<std::mem::MaybeUninit<Desk>>()) });
                    done
                })
            })
            .collect();
        let all = hs.into_iter().flat_map(|h| h.join().unwrap()).collect();
        line.lock().unwrap().1 = true;
        bell.notify_one();
        all
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// Plays games on the CPU and compares both answers to every position in them.
pub fn check(r: &Rules, net: &std::sync::Arc<Net>, games: usize) {
    use crate::agent::{Agent, Brain, value, values};
    let all: Vec<Vec<State>> = crate::train::spread(8, games, |i| {
        let r = r.seat(2 + i % 5);
        let mut rng = crate::rng::Rng::new(i as u64);
        let agents = (0..r.players).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, crate::rng::Rng::new(rng.next()))).collect();
        let mut g = crate::game::Game::new(&r, agents, crate::rng::Rng::new(rng.next()));
        g.trail = Some(vec![]);
        g.play();
        g.trail.take().unwrap()
    });
    let mine: Vec<Vec<Odds>> = all.iter().map(|v| v.iter().map(|s| value(net, r, s)).collect()).collect();
    let theirs = spread(r, &[net], 8, 2, 16, games, |i| values(net, r, &all[i]));
    let (mut worst, mut n) = (0.0f32, 0);
    for (a, b) in mine.iter().flatten().zip(theirs.iter().flatten()) {
        for p in 0..MAXP {
            worst = worst.max((a[p] - b[p]).abs());
            assert!(!b[p].is_nan());
        }
        n += 1;
    }
    println!("{n} positions, biggest difference {worst:.7}");
}

/// How fast the GPU alone goes, by batch size.
pub fn speed(r: &Rules, net: &std::sync::Arc<Net>) {
    use crate::agent::{Agent, Brain};
    let r4 = r.seat(4);
    let mut all: Vec<Pos> = vec![];
    for i in 0..60 {
        let mut rng = crate::rng::Rng::new(i as u64);
        let agents = (0..4).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, crate::rng::Rng::new(rng.next()))).collect();
        let mut g = crate::game::Game::new(&r4, agents, crate::rng::Rng::new(rng.next()));
        g.trail = Some(vec![]);
        g.play();
        all.extend(g.trail.take().unwrap().iter().map(|s| Pos::new(s, 0)));
    }
    let device = Device::system_default().unwrap();
    let lib = device.new_library_with_source(include_str!("score.metal"), &CompileOptions::new()).unwrap();
    let pipe = device.new_compute_pipeline_state_with_function(&lib.get_function("score", None).unwrap()).unwrap();
    println!("wide {} most {}", pipe.thread_execution_width(), pipe.max_total_threads_per_threadgroup());
    let shared = MTLResourceOptions::StorageModeShared;
    let t = table(r);
    let board = device.new_buffer_with_data((&raw const t).cast(), size_of::<Table>() as u64, shared);
    let w = net.pack(r);
    let weights = device.new_buffer_with_data(w.as_ptr().cast(), 4 * w.len() as u64, shared);
    let big: Vec<Pos> = (0..1 << 18).map(|i| all[i * 7919 % all.len()]).collect();
    let ins = device.new_buffer_with_data(big.as_ptr().cast(), (big.len() * size_of::<Pos>()) as u64, shared);
    let outs = device.new_buffer((big.len() * 24) as u64, shared);
    let queue = device.new_command_queue();
    for group in [32u64] {
        for n in [64u64, 256, 1024, 4096, 16384, 1 << 18] {
            let mut v: Vec<f64> = (0..60)
                .map(|_| {
                    objc::rc::autoreleasepool(|| {
                        let t = std::time::Instant::now();
                        let b = queue.new_command_buffer();
                        let e = b.new_compute_command_encoder();
                        e.set_compute_pipeline_state(&pipe);
                        e.set_buffer(0, Some(&ins), 0);
                        e.set_buffer(1, Some(&weights), 0);
                        e.set_buffer(2, Some(&outs), 0);
                        e.set_buffer(3, Some(&board), 0);
                        let _ = group;
                        e.set_threadgroup_memory_length(0, 4 * 7 * 32);
                        e.dispatch_thread_groups(MTLSize::new(n, 1, 1), MTLSize::new(32, 1, 1));
                        e.end_encoding();
                        b.commit();
                        b.wait_until_completed();
                        t.elapsed().as_secs_f64() * 1e6
                    })
                })
                .collect();
            v.sort_by(f64::total_cmp);
            println!("group {group:>4} batch {n:>7}: {:>7.0} us, best {:>7.0}, {:>5.1} M/s", v[30], v[0], n as f64 / v[30]);
        }
    }
}
