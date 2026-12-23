use crate::agent::{Agent, Brain, outcome};
use crate::features::{Features, extract};
use crate::game::Game;
use crate::net::{Net, PARAMS};
use crate::options::{self, Act};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::state::{Debt, NONE, State};
use crate::trade::{Deal, tradeable};
use std::sync::Arc;

fn classic() -> Rules {
    Rules { land_on_go: 200, free_parking_pot: false, auction: true, actions_before_roll: false, ..core() }
}
fn core() -> Rules {
    Rules::load("rules/core.toml").unwrap()
}
/// Every optional switch on, so they keep working while unused.
fn all_on() -> Rules {
    Rules {
        utility_multiplier: 2,
        money_victory: 4000,
        end_on_first_bankruptcy: true,
        buy_mortgaged_on_landing: true,
        ..core()
    }
}
fn give(r: &Rules, s: &mut State, p: usize, group: &str) {
    let g = r.group_names.iter().position(|n| n == group).unwrap();
    for &sp in &r.groups[g] {
        s.owner[sp] = p as u8;
    }
}
fn acts(r: &Rules, s: &State, p: usize, before: bool) -> Vec<Act> {
    let mut v = vec![];
    options::manage(r, s, p, before, &mut v);
    v.iter().map(|o| o.act).collect()
}

#[test]
fn rents() {
    let r = classic();
    let mut s = State::new(&r, 0);
    s.owner[39] = 1;
    assert_eq!(s.rent(&r, 39, 7), 50);
    s.owner[37] = 1;
    assert_eq!(s.rent(&r, 39, 7), 100);
    s.level[39] = 5;
    assert_eq!(s.rent(&r, 39, 7), 2000);
    for (i, sp) in [5, 15, 25, 35].into_iter().enumerate() {
        s.owner[sp] = 2;
        assert_eq!(s.rent(&r, 5, 7), [25, 50, 100, 200][i]);
    }
    s.owner[12] = 3;
    assert_eq!(s.rent(&r, 12, 7), 28);
    assert_eq!(s.rent(&all_on(), 12, 7), 56);
    s.mort[12] = true;
    assert_eq!(s.rent(&r, 12, 7), 0);
}

#[test]
fn landing_odds_match_known_figures() {
    // Published long-run odds put Illinois and the orange/red side on top.
    let l = classic().landing;
    let street = |i: usize| l[i];
    for cold in [1, 3, 6, 37] {
        assert!(street(24) > street(cold) * 1.2, "Illinois vs {cold}");
        assert!(street(19) > street(cold) * 1.1, "New York vs {cold}");
    }
}

#[test]
fn building_is_even_and_uses_bank_stock() {
    let r = classic();
    let mut s = State::new(&r, 0);
    give(&r, &mut s, 0, "orange");
    s.cash[0] = 5000;
    let g = r.board[16].group;
    for n in 1..=15 {
        let sp = s.build_spot(&r, 0, g).unwrap();
        s.build(&r, sp);
        let l: Vec<u8> = r.groups[g].iter().map(|&i| s.level[i]).collect();
        assert!(l.iter().max().unwrap() - l.iter().min().unwrap() <= 1, "{n}: {l:?}");
        s.check(&r).unwrap();
    }
    assert_eq!((s.houses, s.hotels, s.cash[0]), (32, 9, 3500));
    assert!(s.build_spot(&r, 0, g).is_none());
}

#[test]
fn cash_win() {
    let r = all_on();
    let mut s = State::new(&r, 0);
    s.cash[2] = 3999;
    s.check_win(&r);
    assert!(!s.over());
    s.cash[2] = 4000;
    s.check_win(&r);
    assert_eq!(s.winner, 2);
}

#[test]
fn house_rules() {
    let r = core();
    assert!(r.free_parking_pot && !r.auction);
    let agents = (0..4).map(|p| Agent::new(Brain::Bot, p, 0.0, Rng::new(p as u64))).collect();
    let mut g = Game::new(&r, agents, Rng::new(1));
    g.s.pos[0] = 38;
    g.advance(0, 2);
    assert_eq!(g.s.cash[0], 1900);
    g.s.pos[1] = 38;
    g.advance(1, 3);
    assert_eq!(g.s.cash[1], 1700);
    g.s.pos[2] = 4;
    g.land(2, 4, None);
    assert_eq!((g.s.cash[2], g.s.pot), (1300, 200));
    g.s.pos[3] = 20;
    g.land(3, 4, None);
    assert_eq!((g.s.cash[3], g.s.pot), (1700, 0));
}

#[test]
fn first_bankruptcy_can_end_it_with_richest_winning() {
    let r = all_on();
    let mut s = State::new(&r, 0);
    s.cash = [100, 500, 900, 200, 0, 0];
    give(&r, &mut s, 3, "darkblue");
    s.debt = Debt { who: 0, to: 1, amount: 300 };
    s.settle(&r);
    assert!(!s.alive[0]);
    assert_eq!(s.cash[1], 600);
    assert_eq!(s.winner, 3);
}

#[test]
fn classic_bankruptcy_hands_over_deeds_and_goes_on() {
    let r = classic();
    let mut s = State::new(&r, 0);
    s.cash[0] = 10;
    s.owner[1] = 0;
    s.debt = Debt { who: 0, to: 1, amount: 900 };
    s.settle(&r);
    assert!(!s.over() && !s.alive[0]);
    assert_eq!((s.owner[1], s.mort[1], s.next), (1, true, 1));
}

#[test]
fn cannot_raise_cash_to_buy_after_the_roll() {
    let mut s = State::new(&classic(), 0);
    s.cash[0] = 300;
    s.owner[1] = 0;
    s.owner[37] = 0;
    let mut v = vec![];
    options::buy(&classic(), &s, 0, 39, &mut v);
    assert_eq!(v.len(), 2);
    options::buy(&core(), &s, 0, 39, &mut v);
    assert_eq!(v.len(), 1);
}

#[test]
fn landing_on_mortgaged_deed_lets_you_take_it() {
    let r = all_on();
    let mut s = State::new(&r, 0);
    s.owner[39] = 1;
    s.mort[39] = true;
    let mut v = vec![];
    options::buy_mortgaged(&r, &s, 0, 39, &mut v);
    let t = v[1].state;
    assert_eq!((t.owner[39], t.mort[39], t.cash[0], t.cash[1]), (0, false, 1500 - 220, 1500));
}

#[test]
fn trades_respect_bans() {
    let r = all_on();
    let mut s = State::new(&r, 0);
    give(&r, &mut s, 0, "brown");
    s.owner[39] = 0;
    s.owner[5] = 1;
    assert_eq!(tradeable(&r, &s, 0), 1 << 1 | 1 << 3 | 1 << 39);
    s.level[1] = 1;
    assert_eq!(tradeable(&r, &s, 0), 1 << 39);
    let d = Deal { a: 0, b: 1, give: 1 << 39, take: 1 << 5, cash: -100 };
    let t = d.apply(&r, &s).unwrap();
    assert_eq!((t.owner[39], t.owner[5], t.cash[0], t.cash[1]), (1, 0, 1600, 1400));
    assert!(Deal { cash: 1501, ..d }.apply(&r, &s).is_none());
    let bad = std::fs::read_to_string("rules/core.toml").unwrap().replace("\"jail_card\"", "\"rent_pass\"");
    let dir = std::env::temp_dir().join("monopoly-engine-test");
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["board.toml", "cards.toml"] {
        std::fs::copy(format!("rules/{f}"), dir.join(f)).unwrap();
    }
    std::fs::write(dir.join("bad.toml"), bad).unwrap();
    assert!(Rules::load(dir.join("bad.toml").to_str().unwrap()).is_err());
}

#[test]
fn jail_exit_only_before_the_roll() {
    let r = classic();
    let mut s = State::new(&r, 0);
    s.jail[0] = 1;
    assert!(acts(&r, &s, 0, true).contains(&Act::PayJail));
    assert!(!acts(&r, &s, 0, false).contains(&Act::PayJail));
}

#[test]
fn random_and_bot_games_keep_the_books() {
    for r in [classic(), core(), all_on()] {
        for seed in 0..400 {
            let kind = if seed % 2 == 0 { Brain::Random } else { Brain::Bot };
            let agents = (0..4).map(|p| Agent::new(kind.clone(), p, 0.0, Rng::new(seed * 9 + p as u64))).collect();
            let mut bad = None;
            let mut watch = |s: &State, p: usize, e: crate::game::Event| {
                if let crate::game::Event::Choice(o, i) = e {
                    if let Err(x) = o[i].state.check(&r) {
                        bad.get_or_insert(format!("{:?}: {x}", o[i].act));
                    }
                    if r.actions_before_roll && o[0].act == Act::Hold && s.next != p as u8 {
                        bad.get_or_insert("menu offered after the roll".into());
                    }
                }
            };
            let mut g = Game::new(&r, agents, Rng::new(seed));
            g.on_event = Some(&mut watch);
            g.play();
            assert!(g.s.winner != NONE);
            assert!((outcome(&g.s).iter().sum::<f32>() - 1.0).abs() < 1e-5);
            drop(g);
            assert_eq!(bad, None, "seed {seed}");
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    let r = classic();
    let mut s = State::new(&r, 1);
    give(&r, &mut s, 2, "red");
    s.owner[5] = 0;
    s.pos = [3, 18, 30, 7, 0, 0];
    s.alive[3] = false;
    let mut net = Net::new(3);
    let mut f = Features::default();
    extract(&r, &s, &mut f);
    let (a, b) = (net.predict(&f), net.forward(&f).p);
    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5));
    let y = [0.2, 0.5, 0.3, 0.0, 0.0, 0.0];
    let mut g = vec![0.0; PARAMS];
    net.backward(&f, &y, &mut g);
    let mut idx: Vec<usize> = (0..PARAMS).collect();
    idx.sort_by(|a, b| g[*b].abs().total_cmp(&g[*a].abs()));
    let mut junk = vec![0.0; PARAMS];
    for &i in idx.iter().take(400).step_by(13) {
        let w = net.w[i];
        let h = 2e-3;
        net.w[i] = w + h;
        let up = net.backward(&f, &y, &mut junk);
        net.w[i] = w - h;
        let down = net.backward(&f, &y, &mut junk);
        net.w[i] = w;
        let num = (up - down) / (2.0 * h);
        assert!((num - g[i]).abs() < 0.01 + 0.05 * g[i].abs(), "{i}: {num} vs {}", g[i]);
    }
}

#[test]
fn net_games_finish_and_replay_the_same() {
    let r = all_on();
    let net = Arc::new(Net::new(5));
    let play = || {
        let agents = (0..4).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(p as u64))).collect();
        let mut g = Game::new(&r, agents, Rng::new(11));
        g.play();
        (g.s.winner, g.s.rolls, g.s.cash)
    };
    assert_eq!(play(), play());
}
