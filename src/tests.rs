use crate::agent::{Agent, Brain, outcome, value};
use crate::features::{Features, extract};
use crate::game::Game;
use crate::net::{Memory, Net, PARAMS};
use crate::options::{self, Act};
use crate::rng::Rng;
use crate::rules::{Heir, Rules};
use crate::search::{Ask, Book, best_offer};
use crate::state::{Debt, NONE, State};
use crate::trade::{Deal, seats, tradeable};
use std::sync::Arc;

fn house() -> Rules {
    Rules::load("config.example.toml").unwrap()
}
fn official() -> Rules {
    Rules { land_on_go: 200, free_parking_pot: false, auction: true, actions_before_roll: false, bankrupt_deeds: Heir::Creditor, ..house() }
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
    let r = official();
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
    s.mort[12] = true;
    assert_eq!(s.rent(&r, 12, 7), 0);
}

#[test]
fn landing_odds_match_known_figures() {
    // Published long-run odds put Illinois and the orange/red side on top.
    let l = official().landing;
    let street = |i: usize| l[i];
    for cold in [1, 3, 6, 37] {
        assert!(street(24) > street(cold) * 1.2, "Illinois vs {cold}");
        assert!(street(19) > street(cold) * 1.1, "New York vs {cold}");
    }
}

#[test]
fn building_is_even_and_uses_bank_stock() {
    let r = official();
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
fn house_rules() {
    let r = house();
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
fn bankruptcy_hands_over_deeds_and_goes_on() {
    let r = official();
    let mut s = State::new(&r, 0);
    s.cash[0] = 10;
    s.owner[1] = 0;
    s.debt = Debt { who: 0, to: 1, amount: 900 };
    s.settle(&r);
    assert!(!s.over() && !s.alive[0]);
    assert_eq!((s.owner[1], s.mort[1], s.next), (1, true, 1));
}

#[test]
fn bankrupt_deeds_go_back_on_the_market() {
    let r = house();
    let mut s = State::new(&r, 0);
    s.cash[0] = 10;
    s.owner[1] = 0;
    s.jail_cards[0] = 0;
    s.debt = Debt { who: 0, to: 1, amount: 900 };
    s.settle(&r);
    assert_eq!((s.owner[1], s.mort[1], s.jail_cards[0]), (NONE, false, NONE));
    assert_eq!((s.cash[0], s.cash[1]), (0, 1540), "the $10 and the $30 mortgage");
}

#[test]
fn cannot_raise_cash_to_buy_after_the_roll() {
    let mut s = State::new(&official(), 0);
    s.cash[0] = 300;
    s.owner[1] = 0;
    s.owner[37] = 0;
    let mut v = vec![];
    options::buy(&official(), &s, 0, 39, &mut v);
    assert_eq!(v.len(), 2);
    options::buy(&house(), &s, 0, 39, &mut v);
    assert_eq!(v.len(), 1);
}

#[test]
fn trades_respect_bans() {
    let r = official();
    let mut s = State::new(&r, 0);
    give(&r, &mut s, 0, "brown");
    s.owner[39] = 0;
    s.owner[5] = 1;
    assert_eq!(tradeable(&r, &s, 0), 1 << 1 | 1 << 3 | 1 << 39);
    s.level[1] = 1;
    assert_eq!(tradeable(&r, &s, 0), 1 << 39);
    let swap = Deal::EMPTY.send(39, 0, 1).send(5, 1, 0);
    let t = swap.pay(1, 0, 100).apply(&r, &s).unwrap();
    assert_eq!((t.owner[39], t.owner[5], t.cash[0], t.cash[1]), (1, 0, 1600, 1400));
    assert!(swap.pay(1, 0, 1501).apply(&r, &s).is_none());
    assert!(!Deal::EMPTY.send(3, 0, 1).legal(&r, &s), "built group");
    assert!(!Deal::EMPTY.pay(0, 1, 50).legal(&r, &s), "a gift is not a deal");
    let bad = std::fs::read_to_string("config.example.toml").unwrap().replace("\"jail_card\"", "\"rent_pass\"");
    let dir = std::env::temp_dir().join("monopoly-engine-test");
    std::fs::create_dir_all(dir.join("rules")).unwrap();
    for f in ["rules/board.toml", "rules/cards.toml"] {
        std::fs::copy(f, dir.join(f)).unwrap();
    }
    std::fs::write(dir.join("bad.toml"), bad).unwrap();
    assert!(Rules::load(dir.join("bad.toml").to_str().unwrap()).err().unwrap().contains("rent_pass"));
}

#[test]
fn three_way_deal_moves_everything_at_once() {
    let r = official();
    let mut s = State::new(&r, 0);
    (s.owner[1], s.owner[6], s.owner[11]) = (0, 1, 2);
    let d = Deal::EMPTY.send(1, 0, 1).send(6, 1, 2).send(11, 2, 0).pay(0, 2, 50);
    assert_eq!(d.members(), 0b111);
    assert!(d.legal(&r, &s));
    let t = d.apply(&r, &s).unwrap();
    assert_eq!((t.owner[1], t.owner[6], t.owner[11]), (1, 2, 0));
    assert_eq!(t.cash[..3], [1450, 1500, 1550]);
    let mut two = official();
    two.trade.max_players = 2;
    assert!(!d.legal(&two, &s));
}

/// Three players each hold what the next one needs, and the fourth is ahead.
fn triangle(r: &Rules) -> State {
    let mut s = State::new(r, 0);
    for (g, a, b) in [("orange", 0, 1), ("red", 1, 2), ("lightblue", 2, 0)] {
        let g = r.group_names.iter().position(|n| n == g).unwrap();
        for (i, &sp) in r.groups[g].iter().enumerate() {
            s.owner[sp] = if i == 0 { b } else { a };
        }
    }
    give(r, &mut s, 3, "rail");
    give(r, &mut s, 3, "darkblue");
    s
}

#[test]
fn search_finds_deals_that_pay_everyone() {
    let r = house();
    let net = Net::load("models/example.bin").unwrap();
    let s = triangle(&r);
    let before = value(&net, &r, &s);
    let mut found = 0;
    for me in 0..3 {
        let ask = Ask { net: &net, r: &r, s: &s, me, share: 0.5 };
        let Some(d) = best_offer(&ask, &Book::default().leads(&net, &r, &s, me, 0b1111)) else { continue };
        println!("P{me}: {}", d.describe(&r));
        assert!(d.legal(&r, &s), "{}", d.describe(&r));
        let after = value(&net, &r, &d.apply(&r, &s).unwrap());
        for p in seats(d.members()) {
            assert!(after[p] > before[p], "{} hurts P{p}", d.describe(&r));
        }
        found += 1;
    }
    assert_eq!(found, 3);
}

#[test]
fn jail_exit_only_before_the_roll() {
    let r = official();
    let mut s = State::new(&r, 0);
    s.jail[0] = 1;
    assert!(acts(&r, &s, 0, true).contains(&Act::PayJail));
    assert!(!acts(&r, &s, 0, false).contains(&Act::PayJail));
}

#[test]
fn random_and_bot_games_keep_the_books() {
    for r in [official(), house()] {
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

/// `odds` keeps work from the last position. Jumping between games, nets and
/// rules must not leave anything stale behind.
#[test]
fn remembering_the_last_position_changes_nothing() {
    let mut rich = official();
    rich.id ^= 1;
    for b in &mut rich.board {
        b.rent = b.rent.map(|x| 3 * x);
    }
    let mut games = vec![];
    for (i, r) in [official(), rich, official().seat(2)].into_iter().enumerate() {
        let net = Arc::new(Net::shaped(i as u64, crate::net::Shape { width: 32, deep: true, shared: true, left: true, slim: false }));
        let agents = (0..r.players).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.05, Rng::new(p as u64))).collect();
        let mut g = Game::new(&r, agents, Rng::new(9));
        g.trail = Some(vec![]);
        g.play();
        let trail = g.trail.take().unwrap();
        games.push((r, net, trail));
    }
    let mut m = Memory::default();
    let mut f = Features::default();
    let mut rng = Rng::new(1);
    for _ in 0..20_000 {
        let (r, net, trail) = &games[rng.below(games.len())];
        let at = rng.below(trail.len());
        for s in &trail[at..(at + 3).min(trail.len())] {
            extract(r, s, &mut f);
            let (a, b) = (net.odds(r, s, &mut m), net.forward(&f).p);
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} vs {b:?}");
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    let r = official();
    let mut s = State::new(&r, 1);
    give(&r, &mut s, 2, "red");
    s.owner[5] = 0;
    s.pos = [3, 18, 30, 7, 0, 0];
    s.alive[3] = false;
    let mut net = Net::shaped(3, crate::net::Shape { width: 32, deep: true, shared: true, left: true, slim: false });
    let mut f = Features::default();
    extract(&r, &s, &mut f);
    let y = [0.2, 0.5, 0.3, 0.0, 0.0, 0.0];
    let mut g = vec![0.0; PARAMS];
    net.backward(&f, &y, None, &mut g);
    Net::finish(&mut g);
    let mut idx: Vec<usize> = (0..PARAMS).collect();
    idx.sort_by(|a, b| g[*b].abs().total_cmp(&g[*a].abs()));
    let mut junk = vec![0.0; PARAMS];
    for &i in idx.iter().take(400).step_by(13) {
        let w = net.w[i];
        let h = 2e-3;
        net.w[i] = w + h;
        net.refresh();
        let up = net.backward(&f, &y, None, &mut junk);
        net.w[i] = w - h;
        net.refresh();
        let down = net.backward(&f, &y, None, &mut junk);
        net.w[i] = w;
        let num = (up - down) / (2.0 * h);
        assert!((num - g[i]).abs() < 0.01 + 0.05 * g[i].abs(), "{i}: {num} vs {}", g[i]);
    }
}

#[test]
fn net_games_finish_and_replay_the_same() {
    let r = house();
    let net = Arc::new(Net::new(5));
    let play = || {
        let agents = (0..4).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(p as u64))).collect();
        let mut g = Game::new(&r, agents, Rng::new(11));
        g.play();
        (g.s.winner, g.s.rolls, g.s.cash)
    };
    assert_eq!(play(), play());
}

#[test]
fn every_board_payment_goes_in_the_pot() {
    use crate::rules::Kind;
    let r = house();
    let table = || {
        let agents = (0..4).map(|p| Agent::new(Brain::Bot, p, 0.0, Rng::new(p as u64))).collect();
        let mut g = Game::new(&r, agents, Rng::new(1));
        give(&r, &mut g.s, 0, "orange");
        for sp in [16, 18, 19] {
            g.s.level[sp] = 5;
        }
        g
    };
    for d in 0..2 {
        let at = r.board.iter().position(|b| b.kind == [Kind::Chance, Kind::Chest][d]).unwrap();
        for i in 0..r.decks[d].len() {
            let c = r.decks[d][i];
            let due = if c.money < 0 { -c.money } else { 3 * c.per_hotel };
            if due == 0 {
                continue;
            }
            let mut g = table();
            g.stack(d, i as u8);
            g.s.pos[0] = at as u8;
            g.land(0, 7, None);
            assert_eq!((g.s.cash[0], g.s.pot), (1500 - due, due), "{c:?}");
        }
    }
    for (sp, tax) in [(4, 200), (38, 100)] {
        let mut g = table();
        g.s.pos[0] = sp;
        g.land(0, 7, None);
        assert_eq!((g.s.cash[0], g.s.pot), (1500 - tax, tax));
    }
    let mut s = State::new(&r, 0);
    s.jail[0] = 1;
    let mut v = vec![];
    options::manage(&r, &s, 0, true, &mut v);
    let paid = v.iter().find(|o| o.act == Act::PayJail).unwrap().state;
    assert_eq!((paid.cash[0], paid.pot), (1450, 50));
}

/// Owning Boardwalk wins.
struct Instant;
impl crate::variant::Variant for Instant {
    fn ends(&self, _: &Rules, s: &State) -> Option<u8> {
        (s.owner[39] != NONE).then_some(s.owner[39])
    }
}

#[test]
fn a_sure_win_is_never_passed_up() {
    let r = house().with(Arc::new(Instant), "test");
    let mut a = Agent::new(Brain::Net(Arc::new(Net::new(5))), 0, 0.0, Rng::new(1));
    let s = State::new(&r, 0);
    let mut won = s;
    won.owner[39] = 0;
    let opts = [options::Opt::new(Act::Hold, s), options::Opt::new(Act::Other { kind: 1, at: 0, n: 0 }, won)];
    assert_eq!(a.pick(&r, &opts, false), 1);
}

#[test]
fn bankrupt_deeds_can_be_auctioned() {
    let r = Rules { bankrupt_deeds: Heir::Auction, ..house() };
    let agents = (0..4).map(|p| Agent::new(Brain::Bot, p, 0.0, Rng::new(p as u64))).collect();
    let mut g = Game::new(&r, agents, Rng::new(1));
    g.s.cash[0] = 0;
    g.s.owner[39] = 0;
    g.charge(0, 900, 1);
    let w = g.s.owner[39];
    assert!(!g.s.alive[0] && (1..4).contains(&w) && !g.s.mort[39]);
    assert!(g.s.cash[w as usize] < 1700);
}

#[test]
fn net_games_keep_the_books() {
    let r = house();
    let net = Arc::new(Net::load("models/example.bin").unwrap());
    for seed in 0..60 {
        let (agents, rng) = crate::report::table(&r, &net, seed);
        let mut g = Game::new(&r, agents, rng);
        g.play();
        g.s.check(&r).unwrap();
    }
}

/// A copied game where the player says the same thing again has to end the same.
#[test]
fn copied_games_replay_exactly() {
    let r = house();
    let net = std::sync::Arc::new(crate::net::Net::load("models/example.bin").unwrap());
    let mut checked = 0;
    for seed in 0..12 {
        let agents = (0..r.players).map(|p| Agent::new(Brain::Net(net.clone()), p, 0.0, Rng::new(seed * 10 + p as u64))).collect();
        let mut g = Game::new(&r, agents, Rng::new(seed));
        for _ in 0..40 {
            let from = g.fork();
            g.agents.iter_mut().for_each(|a| a.clock = Some(0));
            g.step();
            for p in 0..r.players {
                g.agents[p].clock = None;
                for (i, x) in std::mem::take(&mut g.agents[p].said).into_iter().enumerate() {
                    let mut f = from.fork();
                    f.agents[p].force = Some((from.agents[p].spoke + i, x.did));
                    f.step();
                    assert!(f.s == g.s);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 20, "{checked}");
}

/// Taking the dice out of a result can't shift it, even going by a net that
/// knows nothing.
#[test]
fn luck_averages_out() {
    let r = house();
    let net = std::sync::Arc::new(crate::net::Net::new(3));
    let luck: Vec<f32> = (0..1000)
        .map(|seed| {
            let agents = (0..r.players).map(|p| Agent::new(Brain::Bot, p, 0.0, Rng::new(seed * 10 + p as u64))).collect();
            let mut g = Game::new(&r, agents, Rng::new(seed));
            g.luck = Some((net.clone(), Default::default()));
            g.play();
            g.luck.unwrap().1[0]
        })
        .collect();
    let (mean, off) = crate::beat::mean(&luck);
    assert!(mean.abs() < 1.8 * off, "{mean} +-{off}");
}
