use crate::agent::value;
use crate::game::{Event, Game};
use crate::net::Net;
use crate::options::Act;
use crate::report::table;
use crate::rules::{Heir, Kind, Rules, SPACES};
use crate::state::{DRAW, MAXP, NONE, POT, State};
use crate::trade::{CARD0, Deal, bits, name, seats};
use std::fmt::Write;
use std::sync::Arc;

const PAGE: &str = include_str!("view.html");

struct Step {
    kind: &'static str,
    who: Option<usize>,
    turn: usize,
    text: String,
    note: String,
    dice: Option<(usize, usize)>,
    focus: Vec<usize>,
    deal: Option<Deal>,
    /// How things stand once this step is done.
    s: State,
}

struct Recorder<'a> {
    r: &'a Rules,
    steps: Vec<Step>,
    turn: usize,
    doubles: usize,
    /// Where the last landing was, None between a roll and its landing.
    at: Option<usize>,
    paid_to: u8,
}

fn group(r: &Rules, g: usize) -> String {
    r.group_names[g].replace("lightblue", "light blue").replace("darkblue", "dark blue")
}

fn payee(to: u8) -> String {
    match to {
        NONE => "the bank".into(),
        POT => "the Free Parking pot".into(),
        q => name(q as usize),
    }
}

fn level(l: u8) -> String {
    match l {
        0 => "no houses".into(),
        1 => "1 house".into(),
        5 => "a hotel".into(),
        n => format!("{n} houses"),
    }
}

fn list(v: &[String]) -> String {
    match v {
        [] => String::new(),
        [a] => a.clone(),
        [a @ .., b] => format!("{} and {b}", a.join(", ")),
    }
}

fn seen(s: &State) -> State {
    State { next: 0, rolls: 0, winner: NONE, debt: Default::default(), ..*s }
}

impl<'a> Recorder<'a> {
    fn new(r: &'a Rules, s: &State) -> Self {
        let first = s.next as usize;
        let mut me = Recorder { r, steps: vec![], turn: first, doubles: 0, at: None, paid_to: NONE };
        me.add("start", None, "The game starts".into(), format!("Everyone has ${}. {} goes first.", r.start_cash, name(first)), s);
        me
    }

    fn add(&mut self, kind: &'static str, who: Option<usize>, text: String, note: String, s: &State) -> &mut Step {
        self.steps.push(Step { kind, who, turn: self.turn, text, note, dice: None, focus: vec![], deal: None, s: *s });
        let i = self.steps.len() - 1;
        &mut self.steps[i]
    }

    fn last(&self) -> &Step {
        &self.steps[self.steps.len() - 1]
    }

    fn sp(&self, sp: usize) -> &'a str {
        &self.r.board[sp].name
    }

    fn deck(&self) -> Option<&'a str> {
        self.at.filter(|&a| matches!(self.r.board[a].kind, Kind::Chance | Kind::Chest)).map(|a| self.sp(a))
    }

    /// The game has no event for an offer that nobody can go through with.
    fn dropped(&mut self) {
        if matches!(self.last().kind, "offer" | "counter") {
            let s = self.last().s;
            self.add("refuse", None, "The offer falls through".into(), "Someone in it can't go through with those terms.".into(), &s);
        }
    }

    /// Cards, the pot and going to jail change the state without an event of
    /// their own, so they show up as a difference from the last step.
    fn catch_up(&mut self, s: &State) {
        self.dropped();
        let (kind, a) = (self.last().kind, self.last().s);
        let p = self.turn;
        let who = name(p);
        let deck = self.deck().filter(|_| kind == "land");
        if seen(&a) == seen(s) {
            if let Some(d) = deck
                && s.debt.amount == 0
            {
                self.add("card", Some(p), format!("{who}'s {d} card changes nothing"), String::new(), s);
            }
            return;
        }
        if let Some(sp) = (0..SPACES).find(|&i| a.owner[i] != s.owner[i]) {
            let w = s.owner[sp] as usize;
            let t = format!("{} wins the auction for {} at ${}", name(w), self.sp(sp), a.cash[w] - s.cash[w]);
            self.add("buy", Some(w), t, String::new(), s).focus = vec![sp];
        } else if a.jail[p] == 0 && s.jail[p] > 0 {
            let note = match deck {
                Some(d) => format!("Sent there by a {d} card."),
                None if kind == "roll" => "That was a third double in a row.".into(),
                None => String::new(),
            };
            self.add("jail", Some(p), format!("{who} goes to jail"), note, s).focus = vec![self.r.jail_space];
        } else if s.jail[p] > a.jail[p] {
            let (next, last) = (s.jail[p], self.r.jail_turns);
            let note = if next > last { "No doubles. Out next turn.".into() } else { format!("No doubles. Next try is {next} of {last}.") };
            self.add("jail", Some(p), format!("{who} stays in jail"), note, s).focus = vec![self.r.jail_space];
        } else if a.jail[p] > 0 && s.jail[p] == 0 {
            self.add("jail", Some(p), format!("{who} is out of jail"), String::new(), s).focus = vec![self.r.jail_space];
        } else if a.pos[p] != s.pos[p] && s.cash[p] > a.cash[p] {
            let sp = s.pos[p] as usize;
            self.add("card", Some(p), format!("{who} moves to {}", self.sp(sp)), format!("Collects ${} from GO.", s.cash[p] - a.cash[p]), s).focus = vec![sp];
        } else if a.jail_cards != s.jail_cards {
            self.add("card", Some(p), format!("{who} draws a Get Out of Jail Free card"), String::new(), s);
        } else if let Some(d) = deck {
            self.add("card", Some(p), format!("{who}'s {d} card pays ${}", s.cash[p] - a.cash[p]), String::new(), s);
        } else if a.pot > 0 && s.pot == 0 {
            self.add("card", Some(p), format!("{who} takes ${} from the Free Parking pot", s.cash[p] - a.cash[p]), String::new(), s);
        } else {
            self.add("card", None, "Something changed that the viewer has no words for".into(), String::new(), s);
        }
    }

    fn event(&mut self, s: &State, p: usize, e: Event) {
        let r = self.r;
        let who = name(p);
        match e {
            Event::Choice(o, i) => {
                self.catch_up(s);
                if o[0].act == Act::Hold {
                    self.start_turn(p);
                }
                let plan = o[i].risk.is_some() || r.variant.is_plan(o[i].act);
                self.choice(s, p, o[i].act, if plan { s } else { &o[i].state }, o.len() == 1);
            }
            Event::Rolled(a, b) => {
                self.catch_up(s);
                self.start_turn(p);
                self.at = None;
                let jailed = s.jail[p] > 0;
                self.doubles = if a == b && !jailed { self.doubles + 1 } else { 0 };
                let note = match (jailed, a == b) {
                    (true, true) => "Doubles, so out of jail.",
                    (true, false) => "In jail and needed doubles.",
                    (false, true) if self.doubles == 3 => "Third double in a row.",
                    (false, true) => "Doubles, so another roll after this one.",
                    _ => "",
                };
                self.add("roll", Some(p), format!("{who} rolls {a} + {b} = {}", a + b), note.into(), s).dice = Some((a, b));
            }
            Event::Landed(sp) => {
                self.dropped();
                let a = self.last().s;
                let got = s.cash[p] - a.cash[p];
                let mut note = vec![];
                if got > 0 {
                    note.push(format!("Collects ${got} for {} GO.", if r.board[sp].kind == Kind::Go { "landing on" } else { "passing" }));
                }
                match r.board[sp].kind {
                    Kind::Parking if s.pot > 0 => note.push(format!("The pot has ${}.", s.pot)),
                    Kind::Parking if r.free_parking_pot => note.push("The pot is empty.".into()),
                    Kind::Jail => note.push("Just visiting.".into()),
                    Kind::Street | Kind::Rail | Kind::Utility => note.push(match s.owner[sp] {
                        NONE => format!("Nobody owns it. It costs ${}.", r.board[sp].price),
                        o if o as usize == p => format!("{who} owns it."),
                        o if s.mort[sp] => format!("{} owns it, but it's mortgaged, so no rent.", name(o as usize)),
                        o => format!("{} owns it.", name(o as usize)),
                    }),
                    _ => {}
                }
                let text = match self.deck() {
                    Some(d) => format!("{who}'s {d} card says go to {}", self.sp(sp)),
                    None => format!("{who} lands on {}", self.sp(sp)),
                };
                self.at = Some(sp);
                self.add("land", Some(p), text, note.join(" "), s).focus = vec![sp];
            }
            Event::Paid(x, to) => {
                self.dropped();
                self.paid_to = to;
                let to_whom = payee(to);
                let rent = self.at.is_some_and(|a| r.board[a].ownable());
                let what = match self.at {
                    None => format!("the ${x} jail fine"),
                    Some(_) if rent => format!("{to_whom} ${x} rent"),
                    Some(a) if r.board[a].kind == Kind::Tax => format!("${x} {}", self.sp(a)),
                    Some(_) if (to as usize) < MAXP => format!("{to_whom} ${x}"),
                    Some(_) => format!("${x}"),
                };
                let mut note = vec![];
                if let Some(d) = self.deck() {
                    note.push(format!("From {}'s {d} card.", name(self.turn)));
                }
                if to == POT {
                    note.push("It goes in the Free Parking pot.".into());
                }
                let text = if s.alive[p] {
                    format!("{who} pays {what}")
                } else {
                    note = vec!["Even after selling and mortgaging everything.".into()];
                    format!("{who} owes {what} and can't pay it")
                };
                let focus = self.at.into_iter().collect();
                self.add("pay", Some(p), text, note.join(" "), s).focus = focus;
            }
            Event::BuysFor(d) => {
                self.catch_up(s);
                let sp = d.moves.trailing_zeros() as usize;
                let q = name(d.to[sp] as usize);
                let text = format!("{who} will buy {} for {q}, for ${}", self.sp(sp), d.cash[p]);
                self.add("offer", Some(p), text, format!("{who} pays the bank ${}.", r.board[sp].price), s).deal = Some(*d);
            }
            Event::Favor(a, d) => {
                let q = seats(d.members()).find(|&q| q != p).map_or(String::new(), name);
                self.add("deal", Some(p), format!("{who} {} because {q} paid for it", a.describe(r)), String::new(), s).deal = Some(*d);
            }
            Event::Offer(d) => {
                self.catch_up(s);
                if s.debt.amount == 0 {
                    self.start_turn(s.next as usize);
                }
                let others: Vec<String> = seats(d.members()).filter(|&q| q != p).map(name).collect();
                let note = self.owes(s);
                self.add("offer", Some(p), format!("{who} offers {} a deal", list(&others)), note, s).deal = Some(*d);
            }
            Event::Countered(d) => self.add("counter", Some(p), format!("{who} makes a counteroffer"), String::new(), s).deal = Some(*d),
            Event::Refused => {
                self.add("refuse", Some(p), format!("{who} says no"), "That offer is off the table.".into(), s);
            }
            Event::Deal(d) => {
                let all: Vec<String> = seats(d.members()).map(name).collect();
                let fees: Vec<String> = bits(d.moves)
                    .filter(|&x| x < CARD0 && s.mort[x])
                    .map(|x| format!("{} pays the bank ${} because {} is mortgaged.", name(d.to[x] as usize), r.board[x].interest(), self.sp(x)))
                    .collect();
                self.add("deal", Some(p), format!("{} make a deal", list(&all)), fees.join(" "), s).deal = Some(*d);
            }
            Event::Say(x) => {
                self.dropped();
                self.add("card", Some(p), format!("{who} {x}"), String::new(), s);
            }
            Event::Broke => {
                let to = if (self.paid_to as usize) < MAXP { name(self.paid_to as usize) } else { "the bank".into() };
                let note = match r.bankrupt_deeds {
                    Heir::Creditor => format!("Whatever is left goes to {to}."),
                    Heir::Auction => format!("Any cash goes to {to}, and the properties get auctioned."),
                    Heir::Bank => format!("Any cash goes to {to}, and the properties are for sale again."),
                };
                self.add("broke", Some(p), format!("{who} is bankrupt"), note, s);
            }
        }
    }

    fn start_turn(&mut self, p: usize) {
        if self.turn != p {
            self.turn = p;
            self.doubles = 0;
        }
    }

    fn owes(&self, s: &State) -> String {
        let d = s.debt;
        if d.amount == 0 {
            return String::new();
        }
        let p = d.who as usize;
        format!("{} owes {} ${} and has ${}.", name(p), payee(d.to), d.amount, s.cash[p])
    }

    fn choice(&mut self, s: &State, p: usize, act: Act, t: &State, forced: bool) {
        let r = self.r;
        let who = name(p);
        let after = |c: usize| (0..SPACES).filter(|&i| r.board[i].group == c).collect::<Vec<_>>();
        let (kind, text, focus) = match act {
            Act::Hold => return,
            Act::Buy(sp) => ("buy", format!("{who} buys {} for ${}", self.sp(sp), r.board[sp].price), vec![sp]),
            Act::Decline(sp) if forced => ("pass", format!("{who} can't afford {}", self.sp(sp)), vec![sp]),
            Act::Decline(sp) => ("pass", format!("{who} passes on {}", self.sp(sp)), vec![sp]),
            Act::Bid(sp, b) => ("bid", format!("{who} bids ${b} on {}", self.sp(sp)), vec![sp]),
            Act::PassBid(sp) => ("pass", format!("{who} won't bid more on {}", self.sp(sp)), vec![sp]),
            Act::Build { group: g, .. } => ("build", format!("{who} builds on {}", group(r, g)), after(g)),
            Act::Sell { group: g, houses } => {
                let what = match houses {
                    1 if s.hotels < t.hotels => "a hotel",
                    1 => "a house",
                    _ => "houses",
                };
                ("sell", format!("{who} sells {what} on {}", group(r, g)), after(g))
            }
            Act::Mortgage(sp) => ("mortgage", format!("{who} mortgages {} for ${}", self.sp(sp), r.board[sp].mortgage), vec![sp]),
            Act::Unmortgage(sp) => ("mortgage", format!("{who} pays off the mortgage on {} for ${}", self.sp(sp), r.board[sp].mortgage + r.board[sp].interest()), vec![sp]),
            Act::PayJail => ("jail", format!("{who} pays ${} to leave jail", s.cash[p] - t.cash[p]), vec![r.jail_space]),
            Act::UseJailCard => ("jail", format!("{who} uses a jail card to get out"), vec![r.jail_space]),
            act @ Act::Other { .. } => {
                let words = act.describe(r);
                if words.is_empty() {
                    return;
                }
                ("card", format!("{who} {words}"), vec![])
            }
        };
        // An auction isn't settled until the bidding stops.
        let bidding = matches!(act, Act::Bid(..) | Act::PassBid(_));
        let t = if bidding { s } else { t };
        let mut note = vec![];
        if let Act::Decline(sp) = act {
            note.push(format!("It costs ${} and {who} has ${}.", r.board[sp].price, s.cash[p]));
        }
        let built: Vec<String> = (0..SPACES).filter(|&i| s.level[i] != t.level[i]).map(|i| format!("{} has {}", self.sp(i), level(t.level[i]))).collect();
        if !built.is_empty() {
            note.push(format!("{}.", list(&built)));
        }
        if !matches!(act, Act::Mortgage(_) | Act::Unmortgage(_)) {
            for (word, now) in [("Mortgages", true), ("Pays off the mortgage on", false)] {
                let v: Vec<String> = (0..SPACES).filter(|&i| s.mort[i] != t.mort[i] && t.mort[i] == now).map(|i| self.sp(i).into()).collect();
                if !v.is_empty() {
                    note.push(format!("{word} {}.", list(&v)));
                }
            }
        }
        let owes = self.owes(s);
        if !owes.is_empty() {
            note.push(owes);
        }
        self.add(kind, Some(p), text, note.join(" "), t).focus = focus;
    }

    fn end(&mut self, s: &State) {
        self.catch_up(s);
        let (text, note) = match s.winner {
            DRAW => ("The game is a draw".into(), format!("It hit the limit of {} rolls.", s.rolls)),
            w => (format!("{} wins", name(w as usize)), format!("It took {} rolls.", s.rolls)),
        };
        let who = (s.winner != DRAW).then_some(s.winner as usize);
        self.add("end", who, text, note, s);
    }
}

fn quote(t: &str) -> String {
    let mut out = String::from("\"");
    for c in t.chars() {
        match c {
            '"' | '\\' | '<' | '\u{2028}' | '\u{2029}' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c if c.is_control() => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out + "\""
}

fn seat(p: u8) -> i32 {
    if (p as usize) < MAXP { p as i32 } else { -1 }
}

/// One step as JSON, with only what changed since `a`.
fn json(r: &Rules, net: &Net, a: Option<&State>, x: &Step) -> String {
    let (n, s) = (r.players, &x.s);
    let odds: Vec<i32> = value(net, r, s)[..n].iter().map(|v| (v * 10000.0).round() as i32).collect();
    let mut o = format!("{{\"k\":\"{}\",\"p\":{},\"t\":{},\"r\":{},\"w\":{}", x.kind, x.who.map_or(-1, |p| p as i32), x.turn, s.rolls, quote(&x.text));
    write!(o, ",\"v\":{odds:?}").unwrap();
    if !x.note.is_empty() {
        write!(o, ",\"n\":{}", quote(&x.note)).unwrap();
    }
    if let Some((a, b)) = x.dice {
        write!(o, ",\"d\":[{a},{b}]").unwrap();
    }
    if !x.focus.is_empty() {
        write!(o, ",\"f\":{:?}", x.focus).unwrap();
    }
    if let Some(d) = &x.deal {
        let moves: Vec<[usize; 3]> = bits(d.moves).map(|i| [i, d.from[i] as usize, d.to[i] as usize]).collect();
        write!(o, ",\"g\":{{\"m\":{moves:?},\"c\":{:?},\"w\":{}}}", &d.cash[..n], quote(&d.describe(r))).unwrap();
    }
    if a.is_none_or(|a| a.cash != s.cash) {
        write!(o, ",\"c\":{:?}", &s.cash[..n]).unwrap();
    }
    if a.is_none_or(|a| a.pos != s.pos) {
        write!(o, ",\"x\":{:?}", &s.pos[..n]).unwrap();
    }
    if a.is_none_or(|a| a.jail != s.jail) {
        write!(o, ",\"j\":{:?}", &s.jail[..n]).unwrap();
    }
    if a.is_none_or(|a| a.jail_cards != s.jail_cards) {
        write!(o, ",\"h\":{:?}", s.jail_cards.map(seat)).unwrap();
    }
    if a.is_none_or(|a| a.alive != s.alive) {
        write!(o, ",\"a\":{:?}", &s.alive[..n]).unwrap();
    }
    if a.is_none_or(|a| a.pot != s.pot) {
        write!(o, ",\"m\":{}", s.pot).unwrap();
    }
    let key = |s: &State, i: usize| [seat(s.owner[i]), s.level[i] as i32, s.mort[i] as i32];
    let tiles: Vec<[i32; 4]> = (0..SPACES)
        .filter(|&i| a.map_or([-1, 0, 0], |a| key(a, i)) != key(s, i))
        .map(|i| [i as i32, seat(s.owner[i]), s.level[i] as i32, s.mort[i] as i32])
        .collect();
    if !tiles.is_empty() {
        write!(o, ",\"o\":{tiles:?}").unwrap();
    }
    o + "}"
}

/// Plays the same game as `watch` and writes it as a page to step through.
pub fn view(r: &Rules, net: &Arc<Net>, seed: u64, model: &str) -> Result<String, String> {
    let (agents, rng) = table(r, net, seed);
    let mut g = Game::new(r, agents, rng);
    let mut rec = Recorder::new(r, &g.s);
    let mut log = |s: &State, p: usize, e: Event| rec.event(s, p, e);
    g.on_event = Some(&mut log);
    g.play();
    let last = g.s;
    drop(g);
    rec.end(&last);

    let steps: Vec<String> = (0..rec.steps.len()).map(|i| json(r, net, i.checked_sub(1).map(|j| &rec.steps[j].s), &rec.steps[i])).collect();
    let board: Vec<String> = r
        .board
        .iter()
        .map(|b| {
            let g = if b.ownable() { b.group as i32 } else { -1 };
            format!("[{},\"{}\",{g},{}]", quote(&b.name), format!("{:?}", b.kind).to_lowercase(), if b.kind == Kind::Tax { b.tax } else { b.price })
        })
        .collect();
    let groups: Vec<String> = (0..r.groups.len()).map(|g| format!("[{},{}]", quote(&r.group_names[g]), quote(&group(r, g)))).collect();
    let data = format!(
        "{{\"seed\":{seed},\"model\":{},\"players\":{},\"go\":{},\"jail\":{},\"pot\":{},\"board\":[{}],\"groups\":[{}],\"steps\":[\n{}\n]}}",
        quote(model),
        r.players,
        r.land_on_go,
        r.jail_space,
        r.free_parking_pot,
        board.join(","),
        groups.join(","),
        steps.join(",\n")
    );
    let path = format!("runs/view-{seed}.html");
    std::fs::create_dir_all("runs").map_err(|e| format!("runs: {e}"))?;
    std::fs::write(&path, PAGE.replace("/*GAME*/", &data)).map_err(|e| format!("{path}: {e}"))?;
    Ok(path)
}
