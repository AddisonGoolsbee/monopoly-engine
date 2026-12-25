use crate::agent::{Agent, Brain, value, worth};
use crate::feel::{feel, show};
use crate::game::{Event, Game};
use crate::haggle::{ASKS, TAKE, WALK};
use crate::net::Net;
use crate::options::Act;
use crate::rng::Rng;
use crate::rules::{Kind, Rules, SPACES};
use crate::state::{DRAW, MAXP, NONE, State};
use crate::trade::{CARD0, bits, name};
use crate::train::spread;
use std::sync::Arc;

#[derive(Default, Clone)]
struct Seen {
    rolls: f64,
    draws: f64,
    seat_wins: [f64; MAXP],
    offered: Vec<[f64; 2]>,
    set_owned: [f64; 10],
    set_won: [f64; 10],
    set_level: [[f64; 2]; 10],
    levels: [f64; 6],
    after_build: Vec<i32>,
    jail: [[f64; 2]; 2],
    offers: f64,
    counters: f64,
    deals: f64,
    set_deals: f64,
    big_deals: f64,
    assets: f64,
    first_set: Vec<u32>,
    prices: Vec<(usize, f64)>,
    busts: f64,
    /// Openings by what was asked for. Answers by move.
    opens: [f64; WALK + 1],
    answers: [f64; 3],
}

/// A table of players using `net`, and the dice for their game.
pub fn table(r: &Rules, net: &Arc<Net>, seed: u64) -> (Vec<Agent>, Rng) {
    let mut rng = Rng::new(seed);
    let a = (0..r.players).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(rng.next()))).collect();
    (a, Rng::new(rng.next()))
}

/// Cash the net thinks a deed is worth to `p`, found by bisection.
fn cash_value(net: &Net, r: &Rules, s: &State, p: usize, sp: usize) -> f64 {
    let mut with = *s;
    with.owner[sp] = p as u8;
    let goal = value(net, r, &with)[p];
    let (mut lo, mut hi) = (0, 1500);
    while hi - lo > 5 {
        let mid = (lo + hi) / 2;
        let mut t = *s;
        t.cash[p] += mid;
        if value(net, r, &t)[p] < goal { lo = mid } else { hi = mid }
    }
    lo as f64
}

fn one(r: &Rules, net: &Arc<Net>, seed: u64) -> Seen {
    let (mut agents, rng) = table(r, net, seed);
    agents.iter_mut().for_each(|a| a.clock = Some(0));
    let mut x = Seen { offered: vec![[0.0; 2]; SPACES], ..Default::default() };
    let mut had: [[bool; 10]; MAXP] = Default::default();
    let mut watch = |s: &State, p: usize, e: Event| match e {
        Event::Choice(o, i) => {
            match o[i].act {
                Act::Buy(sp) => x.offered[sp][0] += 1.0,
                Act::Build { group, .. } => {
                    x.after_build.push(o[i].state.cash[p]);
                    for &sp in &r.groups[group] {
                        x.levels[o[i].state.level[sp] as usize] += 1.0;
                    }
                }
                _ => {}
            }
            if let Some(Act::Buy(sp)) = o.get(1).map(|o| o.act) {
                x.offered[sp][1] += 1.0;
                if seed % 4 == 0 && s.rolls < 40 {
                    x.prices.push((sp, cash_value(net, r, s, p, sp)));
                }
            }
            if s.jail[p] > 0 && matches!(o[0].act, Act::Hold) && o.iter().any(|o| o.act == Act::PayJail) {
                let danger = (0..SPACES).filter(|&i| s.owner[i] != p as u8 && s.level[i] >= 3).count();
                let late = (danger >= 3) as usize;
                x.jail[late][1] += 1.0;
                if matches!(o[i].act, Act::PayJail | Act::UseJailCard) {
                    x.jail[late][0] += 1.0;
                }
            }
        }
        Event::Rolled(..) => {
            for g in 0..r.groups.len() {
                let o = s.owner[r.groups[g][0]];
                if o != NONE && s.has_set(r, o as usize, g) {
                    had[o as usize][g] = true;
                    x.set_level[g][0] += r.groups[g].iter().map(|&i| s.level[i] as f64).sum::<f64>() / r.groups[g].len() as f64;
                    x.set_level[g][1] += 1.0;
                }
            }
        }
        Event::Deal(d) => {
            let made = bits(d.moves).any(|sp| {
                sp < CARD0 && r.board[sp].kind == Kind::Street && s.has_set(r, d.to[sp] as usize, r.board[sp].group)
            });
            x.set_deals += made as u8 as f64;
            x.big_deals += (d.members().count_ones() > 2) as u8 as f64;
            x.assets += d.moves.count_ones() as f64;
        }
        Event::Broke => x.busts += 1.0,
        _ => {}
    };
    let mut g = Game::new(r, agents, rng);
    g.on_event = Some(&mut watch);
    g.play();
    let (s, t) = (g.s, g.tally.clone());
    let said: Vec<_> = g.agents.iter_mut().flat_map(|a| a.said.drain(..)).collect();
    drop(g);
    for y in said {
        if y.facts[0] == 1.0 {
            x.opens[y.did] += 1.0;
        } else {
            x.answers[if y.did == TAKE { 0 } else if y.did == WALK { 2 } else { 1 }] += 1.0;
        }
    }
    x.rolls = s.rolls as f64;
    x.offers = t.offers as f64;
    x.counters = t.counters as f64;
    x.deals = t.deals as f64;
    x.first_set.extend(t.first_set);
    if s.winner == DRAW {
        x.draws = 1.0;
        return x;
    }
    let w = s.winner as usize;
    x.seat_wins[w] = 1.0;
    for p in 0..r.players {
        for g in 0..r.groups.len() {
            if had[p][g] {
                x.set_owned[g] += 1.0;
                x.set_won[g] += (p == w) as u8 as f64;
            }
        }
    }
    x
}

fn add(a: &mut Seen, b: Seen) {
    let f = |a: &mut f64, b: f64| *a += b;
    f(&mut a.rolls, b.rolls);
    f(&mut a.draws, b.draws);
    f(&mut a.offers, b.offers);
    f(&mut a.counters, b.counters);
    f(&mut a.deals, b.deals);
    f(&mut a.set_deals, b.set_deals);
    f(&mut a.big_deals, b.big_deals);
    f(&mut a.assets, b.assets);
    f(&mut a.busts, b.busts);
    a.opens.iter_mut().zip(b.opens).for_each(|(a, b)| *a += b);
    a.answers.iter_mut().zip(b.answers).for_each(|(a, b)| *a += b);
    for i in 0..MAXP {
        a.seat_wins[i] += b.seat_wins[i];
        a.levels[i] += b.levels[i];
    }
    for i in 0..SPACES {
        for k in 0..2 {
            a.offered[i][k] += b.offered[i][k];
        }
    }
    for g in 0..10 {
        a.set_owned[g] += b.set_owned[g];
        a.set_won[g] += b.set_won[g];
        for k in 0..2 {
            a.set_level[g][k] += b.set_level[g][k];
        }
    }
    for i in 0..2 {
        for k in 0..2 {
            a.jail[i][k] += b.jail[i][k];
        }
    }
    a.after_build.extend(b.after_build);
    a.first_set.extend(b.first_set);
    a.prices.extend(b.prices);
}

fn median<T: Ord + Copy + Default>(v: &mut [T]) -> T {
    v.sort();
    v.get(v.len() / 2).copied().unwrap_or_default()
}

pub fn report(r: &Rules, net: &Arc<Net>, games: usize, threads: usize, seed: u64) {
    let mut all = spread(threads, games, |i| one(r, net, seed * 1_000_003 + i as u64));
    let mut rolls: Vec<i64> = all.iter().map(|x| x.rolls as i64).collect();
    let mut x = Seen { offered: vec![[0.0; 2]; SPACES], ..Default::default() };
    all.drain(..).for_each(|b| add(&mut x, b));
    let n = games as f64;
    let pct = |a: f64, b: f64| if b > 0.0 { 100.0 * a / b } else { 0.0 };
    println!("## Game");
    println!("rolls per game: median {}, middle 80% {} to {}", median(&mut rolls), rolls[games / 10], rolls[games * 9 / 10]);
    println!("first full set at roll {}", median(&mut x.first_set));
    if x.draws > 0.0 {
        println!("{:.2}% never ended", pct(x.draws, n));
    }
    println!("\n## Buying (when affordable on landing)\n{:<16} {:>6} {:>6} {:>12}", "deed", "price", "buys", "net's price");
    for sp in 0..SPACES {
        if r.board[sp].ownable() {
            let v: Vec<f64> = x.prices.iter().filter(|p| p.0 == sp).map(|p| p.1).collect();
            let avg = v.iter().sum::<f64>() / v.len().max(1) as f64;
            let price = r.board[sp].price;
            println!("{:<16} {price:>6} {:>5.0}% {avg:>6.0} ({:.1}x)", r.board[sp].name, pct(x.offered[sp][0], x.offered[sp][1]), avg / price as f64);
        }
    }
    println!("\n## Sets (fair win rate {:.0}%)\n{:<10} {:>12} {:>9} {:>10}", 100.0 / r.players as f64, "set", "seen/game", "wins", "avg level");
    for g in 0..r.groups.len() {
        println!("{:<10} {:>12.2} {:>8.0}% {:>10.1}", r.group_names[g], x.set_owned[g] / n, pct(x.set_won[g], x.set_owned[g]), x.set_level[g][0] / x.set_level[g][1].max(1.0));
    }
    let built: f64 = x.levels.iter().sum();
    println!("\n## Building");
    println!("level right after building: {}", (1..6).map(|l| format!("{l}: {:.0}%", pct(x.levels[l], built))).collect::<Vec<_>>().join("  "));
    println!("cash kept after building: median ${}", median(&mut x.after_build));
    println!("\n## Jail\npays to leave: {:.0}% when the board is safe, {:.0}% when opponents have 3+ streets at 3 houses", pct(x.jail[0][0], x.jail[0][1]), pct(x.jail[1][0], x.jail[1][1]));
    println!();
    show(&feel(r, net, games, threads, seed));
    println!("\n## Trading, per game");
    println!("{:.1} offers, {:.1} counters, {:.1} deals", x.offers / n, x.counters / n, x.deals / n);
    println!("{:.1} completed a set, {:.1} had 3+ players, {:.1} deeds and cards per deal", x.set_deals / n, x.big_deals / n, x.assets / x.deals.max(1.0));
    let asked: f64 = x.opens[..TAKE].iter().sum();
    println!("opens with an offer {:.0}% of the time it sees a deal, and asks for this share of the gain:", pct(asked, x.opens.iter().sum()));
    println!("  {}", ASKS.iter().zip(x.opens).map(|(a, n)| format!("{:.0}%: {:.0}%", a * 100.0, pct(n, asked))).collect::<Vec<_>>().join("  "));
    let all = x.answers.iter().sum();
    println!("answers an offer: takes it {:.0}%, counters {:.0}%, walks {:.0}%", pct(x.answers[0], all), pct(x.answers[1], all), pct(x.answers[2], all));
}

/// Prints one game, with the net's win odds after each deal and build.
pub fn watch(r: &Rules, net: &Arc<Net>, seed: u64) {
    let (agents, rng) = table(r, net, seed);
    let odds = |v: &[f32; MAXP]| {
        let v: Vec<String> = v[..r.players].iter().map(|v| format!("{:.2}", v * 100.0)).collect();
        format!("[{}]", v.join(" "))
    };
    let mut log = |s: &State, p: usize, e: Event| {
        let who = name(p);
        match e {
            Event::Choice(o, i) => {
                let quiet = matches!(o[i].act, Act::Hold | Act::PassBid(_)) || (o.len() == 1);
                let words = o[i].act.describe(r);
                if !quiet && !words.is_empty() {
                    println!("     {who} {words}  {}", odds(&worth(net, r, &o[i])));
                }
            }
            Event::Rolled(a, b) => println!("{:>4} {who} rolls {a}+{b}   cash {:?}", s.rolls, &s.cash[..r.players]),
            Event::Landed(sp) => println!("     {who} on {}", r.board[sp].name),
            Event::Paid(x, to) => println!("     {who} pays ${x}{}", if (to as usize) < MAXP { format!(" to {}", name(to as usize)) } else { String::new() }),
            Event::BuysFor(d) => println!("  ?  {who} buys it for someone else: {}", d.describe(r)),
            Event::Favor(a, d) => println!("  =  {who} {} for a price: {}", a.describe(r), d.describe(r)),
            Event::Offer(d) => println!("  ?  {who} offers: {}", d.describe(r)),
            Event::Countered(d) => println!("  ?  {who} counters: {}", d.describe(r)),
            Event::Refused => println!("  x  {who} refuses"),
            Event::Deal(d) => println!("  =  deal: {}  {}", d.describe(r), odds(&value(net, r, s))),
            Event::Broke => println!("     {who} is bankrupt"),
            Event::Say(x) => println!("     {who} {x}"),
        }
    };
    let mut g = Game::new(r, agents, rng);
    g.on_event = Some(&mut log);
    let w = g.play();
    drop(g);
    if w == DRAW { println!("draw") } else { println!("{} wins", name(w as usize)) }
}
