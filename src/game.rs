use crate::agent::{Agent, Reply};
use crate::options::{self, Act, Opt};
use crate::rng::Rng;
use crate::rules::{Card, Kind, Rules, SPACES};
use crate::state::{DRAW, Debt, MAXP, NONE, POT, State};
use crate::search::Book;
use crate::trade::{Deal, seats};

#[derive(Default, Clone)]
pub struct Tally {
    pub offers: u32,
    pub counters: u32,
    pub deals: u32,
    pub first_set: Option<u32>,
}

/// Plays one game start to finish. Written as straight-line code: a rule is
/// a few lines where it happens, and choices go through `ask`.
pub struct Game<'a> {
    pub r: &'a Rules,
    pub s: State,
    pub agents: Vec<Agent>,
    pub tally: Tally,
    /// Positions seen, for training.
    pub trail: Option<Vec<State>>,
    pub on_event: Option<&'a mut dyn FnMut(&State, usize, Event)>,
    rng: Rng,
    decks: [Vec<u8>; 2],
    opts: Vec<Opt>,
    book: Book,
}

pub enum Event<'e> {
    Choice(&'e [Opt], usize),
    Rolled(usize, usize),
    Landed(usize),
    Paid(i32, u8),
    Offer(&'e Deal),
    Countered(&'e Deal),
    Refused,
    Deal(&'e Deal),
    Broke,
}

impl<'a> Game<'a> {
    pub fn new(r: &'a Rules, agents: Vec<Agent>, mut rng: Rng) -> Self {
        let first = rng.below(r.players);
        let mut decks = [0, 1].map(|d: usize| (0..r.decks[d].len() as u8).collect::<Vec<_>>());
        for d in &mut decks {
            rng.shuffle(d);
        }
        Game {
            r,
            s: State::new(r, first),
            agents,
            tally: Tally::default(),
            trail: None,
            on_event: None,
            rng,
            decks,
            opts: Vec::with_capacity(64),
            book: Book::default(),
        }
    }

    fn event(&mut self, p: usize, e: Event) {
        if let Some(f) = &mut self.on_event {
            f(&self.s, p, e);
        }
    }

    fn mark(&mut self) {
        if let Some(t) = &mut self.trail
            && !self.s.over()
            && t.last() != Some(&self.s)
        {
            t.push(self.s);
        }
    }

    /// Lets `p` choose from `self.opts` and applies the result.
    fn ask(&mut self, p: usize, must: bool) -> Act {
        let i = self.agents[p].pick(self.r, &self.opts, must);
        if let Some(f) = &mut self.on_event {
            f(&self.s, p, Event::Choice(&self.opts, i));
        }
        self.s = self.opts[i].state;
        self.opts[i].act
    }

    pub fn play(&mut self) -> u8 {
        while !self.s.over() {
            if self.s.rolls >= self.r.max_rolls {
                self.s.winner = DRAW;
                break;
            }
            self.turn(self.s.next as usize);
        }
        self.s.winner
    }

    fn turn(&mut self, p: usize) {
        let mut doubles = 0;
        loop {
            self.s.next = p as u8;
            self.mark();
            self.trading(p);
            self.manage(p, true);
            if self.s.over() {
                return;
            }
            self.mark();
            if self.tally.first_set.is_none()
                && (0..self.r.groups.len()).any(|g| {
                    let o = self.s.owner[self.r.groups[g][0]];
                    self.r.board[self.r.groups[g][0]].kind == Kind::Street && o != NONE && self.s.has_set(self.r, o as usize, g)
                })
            {
                self.tally.first_set = Some(self.s.rolls);
            }

            self.s.rolls += 1;
            let (a, b) = (self.rng.die(), self.rng.die());
            self.event(p, Event::Rolled(a, b));
            let mut again = a == b;
            self.s.next = self.s.after(p) as u8;
            if self.s.jail[p] > 0 {
                again = false;
                if a != b {
                    if self.s.jail[p] < self.r.jail_turns {
                        self.s.jail[p] += 1;
                        return;
                    }
                    self.charge(p, self.r.jail_fine, if self.r.free_parking_pot { POT } else { NONE });
                    if self.s.over() || !self.s.alive[p] {
                        return;
                    }
                }
                self.s.jail[p] = 0;
            }
            if again {
                doubles += 1;
                if doubles == 3 {
                    self.jail(p);
                    return;
                }
                self.s.next = p as u8;
            }
            self.advance(p, a + b);
            self.land(p, (a + b) as i32, None);
            if self.s.over() {
                return;
            }
            if !self.r.actions_before_roll && self.s.alive[p] {
                self.manage(p, false);
            }
            if self.s.over() || self.s.next != p as u8 {
                return;
            }
        }
    }

    fn manage(&mut self, p: usize, before_roll: bool) {
        for _ in 0..12 {
            if self.s.over() || !self.s.alive[p] {
                return;
            }
            options::manage(self.r, &self.s, p, before_roll, &mut self.opts);
            if self.ask(p, false) == Act::Hold {
                return;
            }
        }
    }

    fn trading(&mut self, p: usize) {
        // Looking for deals is most of the cost of a game, so training samples it.
        let skip = self.trail.is_some() && self.rng.below(3) != 0;
        if self.r.trade.allow.is_empty() || self.s.over() || skip {
            return;
        }
        let mut q = p;
        loop {
            for _ in 0..self.r.trade.offers_per_turn {
                if self.s.over() || !self.offer(q) {
                    break;
                }
            }
            if self.s.over() || !self.r.trade.anyone_can_offer {
                return;
            }
            q = self.s.after(q);
            if q == p {
                return;
            }
        }
    }

    /// Makes the best offer, then the next best without whoever refused.
    /// True if a deal was struck.
    fn offer(&mut self, p: usize) -> bool {
        let mut no = 0u8;
        while (no.count_ones() as usize) + 1 < self.s.players().count() {
            let Some(deal) = self.agents[p].propose(self.r, &self.s, &mut self.book, no) else { return false };
            match self.haggle(p, deal) {
                None => return true,
                Some(q) => no |= 1 << q,
            }
        }
        false
    }

    /// Goes around until everyone in the deal says yes to the same terms. A
    /// counteroffer starts the count over. Returns whoever walked away.
    fn haggle(&mut self, p: usize, mut deal: Deal) -> Option<usize> {
        self.tally.offers += 1;
        self.event(p, Event::Offer(&deal));
        let first = deal;
        let other = |d: &Deal| seats(d.members()).find(|&q| q != p).unwrap_or(p);
        let mut yes = 1u8 << p;
        let mut last = p;
        let mut round = 0;
        loop {
            if !deal.legal(self.r, &self.s) {
                return Some(other(&first));
            }
            let who = deal.members();
            let Some(q) = (1..=MAXP).map(|d| (last + d) % MAXP).find(|&q| who & !yes & 1 << q != 0) else { break };
            match self.agents[q].respond(self.r, &self.s, &mut self.book, &deal, round) {
                Reply::Accept => yes |= 1 << q,
                Reply::Reject => {
                    self.event(q, Event::Refused);
                    self.book.refuse(&self.s, &first);
                    return Some(if q == p { other(&first) } else { q });
                }
                Reply::Counter(d) => {
                    self.tally.counters += 1;
                    self.event(q, Event::Countered(&d));
                    deal = d;
                    yes = 1 << q;
                    round += 1;
                }
            }
            last = q;
        }
        let Some(t) = deal.apply(self.r, &self.s) else { return Some(other(&first)) };
        self.s = t;
        self.tally.deals += 1;
        self.event(last, Event::Deal(&deal));
        None
    }

    fn jail(&mut self, p: usize) {
        self.s.pos[p] = self.r.jail_space as u8;
        self.s.jail[p] = 1;
        self.s.next = self.s.after(p) as u8;
    }

    /// Moves forward, paying the GO money.
    pub fn advance(&mut self, p: usize, steps: usize) {
        let to = self.s.pos[p] as usize + steps;
        self.s.pos[p] = (to % SPACES) as u8;
        if to >= SPACES {
            self.s.cash[p] += if to == SPACES { self.r.land_on_go } else { self.r.go_salary };
            self.repay(p);
        }
    }

    /// Pays an installment on each loan.
    fn repay(&mut self, p: usize) {
        for q in 0..MAXP {
            let due = (self.s.owes[p][q] as i32).min(self.r.trade.loan_payment);
            self.s.owes[p][q] -= due as u16;
            self.charge(p, due, q as u8);
        }
    }

    /// Takes a payment, forced sales and all. Trading is still open to the debtor.
    fn charge(&mut self, p: usize, amount: i32, to: u8) {
        if amount <= 0 || self.s.over() {
            return;
        }
        self.s.debt = Debt { who: p as u8, to, amount };
        if self.s.cash[p] < amount {
            for _ in 0..self.r.trade.offers_per_turn {
                if self.r.trade.allow.is_empty() || self.s.cash[p] >= amount || !self.offer(p) {
                    break;
                }
            }
            while self.s.cash[p] < amount && self.s.liquid(self.r, p) >= amount {
                options::liquidate(self.r, &self.s, p, &mut self.opts);
                if self.opts.is_empty() {
                    break;
                }
                self.ask(p, true);
            }
        }
        self.s.settle(self.r);
        self.event(p, Event::Paid(amount, to));
        if !self.s.alive[p] {
            self.event(p, Event::Broke);
        }
    }

    pub fn land(&mut self, p: usize, dice: i32, card: Option<Card>) {
        if self.s.over() || !self.s.alive[p] {
            return;
        }
        let r = self.r;
        let sp = self.s.pos[p] as usize;
        let b = &r.board[sp];
        self.event(p, Event::Landed(sp));
        let pot = if r.free_parking_pot { POT } else { NONE };
        match b.kind {
            Kind::Go | Kind::Jail => {}
            Kind::Parking => {
                self.s.cash[p] += self.s.pot;
                self.s.pot = 0;
            }
            Kind::GoToJail => self.jail(p),
            Kind::Tax => self.charge(p, b.tax, pot),
            Kind::Chance => self.draw(p, 0, dice, pot),
            Kind::Chest => self.draw(p, 1, dice, pot),
            Kind::Street | Kind::Rail | Kind::Utility => match self.s.owner[sp] {
                NONE => {
                    options::buy(r, &self.s, p, sp, &mut self.opts);
                    let passed = matches!(self.ask(p, false), Act::Decline(_));
                    if passed && r.auction {
                        self.auction(p, sp);
                    }
                }
                o if o as usize == p => {}
                _ if self.s.mort[sp] => {}
                o => {
                    let rent = match card {
                        Some(c) if b.kind == Kind::Utility => c.rent * dice,
                        Some(c) => c.rent * self.s.rent(r, sp, dice),
                        None => self.s.rent(r, sp, dice),
                    };
                    self.charge(p, rent, o);
                }
            },
        }
    }

    fn auction(&mut self, p: usize, sp: usize) {
        let mut live = self.s.alive;
        let mut lead: Option<(usize, i32)> = None;
        let mut q = p;
        let sold = |s: &State, w: Option<(usize, i32)>| {
            let mut t = *s;
            if let Some((w, bid)) = w {
                t.owner[sp] = w as u8;
                t.cash[w] -= bid;
            }
            t
        };
        loop {
            let others = (0..MAXP).filter(|&i| live[i] && lead.is_none_or(|l| l.0 != i)).count();
            if others == 0 {
                break;
            }
            if live[q] && lead.is_none_or(|l| l.0 != q) {
                self.opts.clear();
                self.opts.push(Opt { act: Act::PassBid(sp), state: sold(&self.s, lead) });
                let price = lead.map_or(0, |l| l.1);
                for up in [10, 50] {
                    let bid = price + up;
                    if bid <= self.s.cash[q] {
                        self.opts.push(Opt { act: Act::Bid(sp, bid), state: sold(&self.s, Some((q, bid))) });
                    }
                }
                let i = self.agents[q].pick(self.r, &self.opts, false);
                if let Some(f) = &mut self.on_event {
                    f(&self.s, q, Event::Choice(&self.opts, i));
                }
                match self.opts[i].act {
                    Act::Bid(_, b) => lead = Some((q, b)),
                    _ => live[q] = false,
                }
            }
            q = (q + 1) % self.s.np as usize;
        }
        self.s = sold(&self.s, lead);
    }

    fn draw(&mut self, p: usize, d: usize, dice: i32, pot: u8) {
        let r = self.r;
        let mut i = self.decks[d].remove(0);
        self.decks[d].push(i);
        if r.decks[d][i as usize].jail_free && self.s.jail_cards[d] != NONE {
            i = self.decks[d].remove(0);
            self.decks[d].push(i);
        }
        let c = r.decks[d][i as usize];
        let pos = self.s.pos[p] as usize;
        if let Some(to) = c.go {
            self.advance(p, (to as usize + SPACES - pos - 1) % SPACES + 1);
            self.land(p, dice, None);
        } else if let Some(kind) = c.nearest {
            let to = r.nearest(pos, kind);
            self.advance(p, (to + SPACES - pos) % SPACES);
            let dice = if kind == Kind::Utility { (self.rng.die() + self.rng.die()) as i32 } else { dice };
            self.land(p, dice, Some(c));
        } else if c.back > 0 {
            self.s.pos[p] = ((pos + SPACES - c.back as usize) % SPACES) as u8;
            self.land(p, dice, None);
        } else if c.jail {
            self.jail(p);
        } else if c.jail_free {
            self.s.jail_cards[d] = p as u8;
        } else if c.money > 0 {
            self.s.cash[p] += c.money;
        } else if c.money < 0 {
            self.charge(p, -c.money, pot);
        } else if c.each != 0 {
            for q in self.s.players().filter(|&q| q != p) {
                if self.s.over() || !self.s.alive[p] {
                    break;
                }
                let (from, to) = if c.each > 0 { (q, p) } else { (p, q) };
                self.charge(from, c.each.abs(), to as u8);
            }
        } else {
            let due: i32 = self
                .s
                .owned(p)
                .map(|i| match self.s.level[i] {
                    5 => c.per_hotel,
                    l => l as i32 * c.per_house,
                })
                .sum();
            self.charge(p, due, pot);
        }
    }
}
