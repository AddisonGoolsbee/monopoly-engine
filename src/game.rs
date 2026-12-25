use crate::agent::{Agent, EDGE, Reply, guess, value};
use crate::net::Net;
use crate::options::{self, Act, Opt};
use crate::rng::Rng;
use crate::rules::{Card, Heir, Kind, Rules, SPACES, TradeItem};
use crate::state::{DRAW, Debt, MAXP, NONE, POT, State};
use crate::search::{Book, fee};
use crate::trade::{Deal, bits, seats, tradeable};
use crate::variant::Walk;
use std::sync::Arc;

#[derive(Default, Clone)]
pub struct Tally {
    pub offers: u32,
    pub counters: u32,
    pub deals: u32,
    pub first_set: Option<u32>,
}

/// Odds that one more counteroffer ends the talks. Without it, holding out for
/// more is free and nobody ever says yes.
pub const SOUR: f32 = 0.15;

/// Plays one game start to finish. Written as straight-line code: a rule is
/// a few lines where it happens, and choices go through `ask`.
pub struct Game<'a> {
    pub r: &'a Rules,
    pub s: State,
    pub agents: Vec<Agent>,
    pub tally: Tally,
    /// Positions seen, for training.
    pub trail: Option<Vec<State>>,
    /// The luck so far at each of them.
    pub lucks: Vec<[f32; MAXP]>,
    pub on_event: Option<&'a mut dyn FnMut(&State, usize, Event)>,
    pub rng: Rng,
    /// Apart from `rng`, so the dice stay the same whatever else happens.
    dice: Rng,
    /// How much the dice have helped each player so far, going by a net's odds.
    pub luck: Option<(Arc<Net>, [f32; MAXP])>,
    /// False when the last risky choice went wrong.
    pub lucky: bool,
    /// Is this turn going on after doubles?
    pub again: bool,
    /// Did this landing get them the deed?
    pub bought: bool,
    /// The choices on offer. Fill it, then `ask`.
    pub opts: Vec<Opt>,
    decks: [Vec<u8>; 2],
    pub book: Book,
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
    /// About to buy the deed they're on for somebody else. The deal comes next.
    BuysFor(&'e Deal),
    /// Makes a move because somebody paid for it.
    Favor(Act, &'e Deal),
    Broke,
    /// A variant telling what happened, after the player's name.
    Say(&'e str),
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
            lucks: vec![],
            on_event: None,
            dice: Rng::new(rng.next()),
            luck: None,
            rng,
            lucky: true,
            again: false,
            bought: false,
            decks,
            opts: Vec::with_capacity(64),
            book: Book::default(),
        }
    }

    pub fn event(&mut self, p: usize, e: Event) {
        if let Some(f) = &mut self.on_event {
            f(&self.s, p, e);
        }
    }

    /// Puts one card on top of its deck.
    #[cfg(test)]
    pub fn stack(&mut self, d: usize, card: u8) {
        self.decks[d].retain(|&c| c != card);
        self.decks[d].insert(0, card);
    }

    fn mark(&mut self) {
        if let Some(t) = &mut self.trail
            && !self.s.over()
            && t.last() != Some(&self.s)
        {
            t.push(self.s);
            self.lucks.push(self.luck.as_ref().map_or([0.0; MAXP], |x| x.1));
        }
    }

    /// Lets `p` choose from `self.opts`, without doing it yet.
    pub fn choose(&mut self, p: usize, must: bool) -> usize {
        let i = self.agents[p].pick(self.r, &self.opts, must);
        if let Some(f) = &mut self.on_event {
            f(&self.s, p, Event::Choice(&self.opts, i));
        }
        i
    }

    /// Lets `p` choose from `self.opts` and applies the result.
    pub fn ask(&mut self, p: usize, must: bool) -> Act {
        let i = self.choose(p, must);
        let o = &self.opts[i];
        self.lucky = o.risk.as_ref().is_none_or(|x| self.rng.unit() >= x.0);
        self.s = if self.lucky { o.state } else { o.risk.as_ref().unwrap().1 };
        self.s.check_win(self.r);
        let act = o.act;
        if o.risk.is_some() {
            let words = self.r.variant.result(self.r, act, self.lucky);
            self.event(p, Event::Say(&words));
        }
        act
    }

    pub fn play(&mut self) -> u8 {
        self.r.variant.start(self);
        self.go_on()
    }

    /// Plays from wherever the game is to the end.
    pub fn go_on(&mut self) -> u8 {
        while !self.s.over() {
            if self.s.rolls >= self.r.max_rolls {
                self.s.winner = DRAW;
                break;
            }
            self.turn(self.s.next as usize);
        }
        self.s.winner
    }

    /// One turn, doubles and all. For stopping between turns, call it instead
    /// of `play`.
    pub fn step(&mut self) {
        self.turn(self.s.next as usize);
    }

    /// A copy that goes on exactly the same way, dice included.
    pub fn fork(&self) -> Game<'a> {
        Game {
            r: self.r,
            s: self.s,
            agents: self.agents.clone(),
            tally: self.tally.clone(),
            trail: None,
            lucks: vec![],
            on_event: None,
            rng: self.rng.clone(),
            dice: self.dice.clone(),
            luck: self.luck.clone(),
            lucky: self.lucky,
            again: self.again,
            bought: self.bought,
            opts: Vec::with_capacity(64),
            decks: self.decks.clone(),
            book: self.book.clone(),
        }
    }

    fn turn(&mut self, p: usize) {
        let mut doubles = 0;
        loop {
            self.s.next = p as u8;
            self.mark();
            self.again = doubles > 0;
            if !self.again {
                self.s.did = 0;
            }
            self.r.variant.turn(self, p);
            if self.s.over() || self.s.next != p as u8 {
                return;
            }
            self.trading(p);
            self.manage(p, true);
            if self.s.over() || self.s.next != p as u8 {
                return;
            }
            self.r.variant.before_roll(self, p);
            if self.s.over() || !self.s.alive[p] {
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
            let walk = self.r.variant.walk(&self.s, p);
            let (a, b) = (self.dice.die(), if walk.one_die { 0 } else { self.dice.die() });
            self.event(p, Event::Rolled(a, b));
            if walk == Walk::default() {
                self.count_luck(p, a + b, a == b);
            }
            self.r.variant.rolled(self, p, a, b);
            let mut again = a == b;
            self.s.next = self.s.after(p) as u8;
            if self.s.jail[p] > 0 {
                again = false;
                if a != b && self.r.variant.stuck(self, p) {
                    return;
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
            if walk.back {
                self.back_up(p, a + b);
            } else {
                self.advance(p, a + b);
            }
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

    /// Adds how this roll compares to the average one. It's zero on average
    /// however wrong the net is, so taking it off a result removes noise and
    /// changes nothing else.
    fn count_luck(&mut self, p: usize, rolled: usize, double: bool) {
        let Some((net, _)) = &self.luck else { return };
        let stays = |double: bool| self.s.jail[p] > 0 && !double;
        let after = |sum: usize, double: bool| if stays(double) { value(net, self.r, &self.s) } else { self.after_roll(net, p, sum) };
        let mut usual = [0.0; MAXP];
        let mut add = |ways: f32, v: [f32; MAXP]| (0..MAXP).for_each(|i| usual[i] += v[i] * ways / 36.0);
        if self.s.jail[p] > 0 {
            add(30.0, after(0, false));
            (1..=6).for_each(|d| add(1.0, after(2 * d, true)));
        } else {
            (2..=12).for_each(|sum| add(6.0 - (sum as f32 - 7.0).abs(), after(sum, false)));
        }
        let real = after(rolled, double);
        let luck = &mut self.luck.as_mut().unwrap().1;
        (0..MAXP).for_each(|i| luck[i] += real[i] - usual[i]);
    }

    /// Odds if `p` moves this far, pays the rent or tax, and buys what's for
    /// sale if that's better. Cards are left out.
    fn after_roll(&self, net: &Net, p: usize, steps: usize) -> [f32; MAXP] {
        let r = self.r;
        let mut s = self.s;
        let to = s.pos[p] as usize + steps;
        let sp = to % SPACES;
        s.pos[p] = sp as u8;
        s.jail[p] = 0;
        s.next = s.after(p) as u8;
        if to >= SPACES {
            s.cash[p] += if to == SPACES { r.land_on_go } else { r.go_salary };
        }
        let b = &r.board[sp];
        let owed = match b.kind {
            Kind::GoToJail => {
                s.pos[p] = r.jail_space as u8;
                s.jail[p] = 1;
                None
            }
            Kind::Parking => {
                s.cash[p] += s.pot;
                s.pot = 0;
                None
            }
            Kind::Tax => Some((b.tax, if r.variant.pot(r, &s) { POT } else { NONE })),
            Kind::Street | Kind::Rail | Kind::Utility if s.owner[sp] != NONE && s.owner[sp] as usize != p && !s.mort[sp] => Some((s.rent(r, sp, steps as i32), s.owner[sp])),
            _ => None,
        };
        if let Some((amount, to)) = owed {
            s.debt = Debt { who: p as u8, to, amount };
        }
        let v = value(net, r, &s);
        if b.ownable() && s.owner[sp] == NONE && s.cash[p] >= b.price {
            s.cash[p] -= b.price;
            s.owner[sp] = p as u8;
            let bought = value(net, r, &s);
            if bought[p] > v[p] {
                return bought;
            }
        }
        v
    }

    /// "Give me $200 and I'll do it." Strikes the best deal of that kind that
    /// beats what `p` would do alone, for them and for whoever pays.
    fn favor(&mut self, p: usize) -> bool {
        let r = self.r;
        if self.s.over() || self.s.players().count() < 3 || !r.allows(TradeItem::Cash) {
            return false;
        }
        let mut can = vec![];
        r.variant.favors(r, &self.s, p, &mut can);
        // Training samples it, like other deals.
        if can.is_empty() || self.trail.is_some() && self.rng.below(3) != 0 {
            return false;
        }
        let Some(net) = self.agents[p].net() else { return false };
        let see = |s: &State, me: usize| r.variant.seen(s, me);
        let alone = |net: &Net, me: usize| self.opts.iter().filter(|o| o.risk.is_none()).map(|o| guess(net, r, &see(&o.state, me))).max_by(|a, b| a[p].total_cmp(&b[p])).unwrap();
        let mine = alone(&net, p);
        let joint = |v: &[f32; MAXP], q: usize| v[p] + v[q] - mine[p] - mine[q];
        let mut leads: Vec<(f32, usize, usize)> = vec![];
        for (i, o) in can.iter().enumerate() {
            let v = guess(&net, r, &see(&o.state, p));
            leads.extend(self.s.players().filter(|&q| q != p).map(|q| (joint(&v, q), i, q)).filter(|x| x.0 > 0.0));
        }
        leads.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut best: Option<(f32, usize, usize, Deal)> = None;
        for &(_, i, q) in leads.iter().take(4) {
            let t = see(&can[i].state, p);
            // For cash, or one of their deeds with cash either way.
            let mut pays = vec![Deal::EMPTY];
            pays.extend(bits(tradeable(r, &t, q)).map(|x| Deal::EMPTY.send(x, q, p)));
            for pay in pays {
                let Some(gain) = pay.apply(r, &t).map(|t| joint(&guess(&net, r, &t), q)) else { continue };
                if gain < 2.0 * EDGE || best.as_ref().is_some_and(|b| gain < 2.0 * b.0) {
                    continue;
                }
                let least = if pay.moves == 0 { 0 } else { -t.cash[p] };
                if let Some((gain, cash)) = fee(&net, r, &t, &mine, &pay, p, q, 100, least)
                    && best.as_ref().is_none_or(|b| gain > b.0)
                {
                    best = Some((gain, i, q, pay.pay(q, p, cash)));
                }
            }
        }
        let Some((_, i, q, deal)) = best else { return false };
        let Some(after) = deal.apply(r, &can[i].state) else { return false };
        // Whoever pays checks it with their own net.
        let Some(theirs) = self.agents[q].net() else { return false };
        if guess(&theirs, r, &see(&after, q))[q] - alone(&theirs, q)[q] < EDGE {
            return false;
        }
        self.s = after;
        self.tally.deals += 1;
        self.event(p, Event::Favor(can[i].act, &deal));
        self.s.check_win(r);
        true
    }

    fn manage(&mut self, p: usize, before_roll: bool) {
        let mut asks = before_roll;
        for _ in 0..12 {
            if self.s.over() || !self.s.alive[p] {
                return;
            }
            options::manage(self.r, &self.s, p, before_roll, &mut self.opts);
            if before_roll {
                self.r.variant.moves(self.r, &self.s, p, &mut self.opts);
            }
            if asks && self.favor(p) {
                continue;
            }
            asks = false;
            self.r.variant.notices(self.r, &self.s, p, &mut self.opts);
            if self.ask(p, false) == Act::Hold || self.s.next != p as u8 && before_roll {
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

    fn clock(&mut self, p: usize) {
        if let Some(t) = &self.trail {
            self.agents[p].clock = Some(t.len());
            self.agents[p].luck = self.luck.as_ref().map_or(0.0, |x| x.1[p]);
        }
    }

    /// Makes the best offer, then the next best without whoever refused.
    /// True if a deal was struck.
    fn offer(&mut self, p: usize) -> bool {
        let mut no = 0u8;
        while (no.count_ones() as usize) + 1 < self.s.players().count() {
            self.clock(p);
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
            self.clock(q);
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
                    if self.rng.unit() < SOUR {
                        let fed_up = (1..MAXP).map(|d| (q + d) % MAXP).find(|&x| deal.members() >> x & 1 == 1).unwrap();
                        self.event(fed_up, Event::Refused);
                        self.book.refuse(&self.s, &first);
                        return Some(other(&first));
                    }
                }
            }
            last = q;
        }
        let Some(t) = deal.apply(self.r, &self.s) else { return Some(other(&first)) };
        self.s = t;
        self.tally.deals += 1;
        self.event(last, Event::Deal(&deal));
        self.s.check_win(self.r);
        None
    }

    pub fn jail(&mut self, p: usize) {
        self.s.pos[p] = self.r.jail_space as u8;
        self.s.jail[p] = 1;
        self.s.next = self.s.after(p) as u8;
    }

    /// Moves forward, paying the GO money.
    pub fn advance(&mut self, p: usize, steps: usize) {
        let to = self.s.pos[p] as usize + steps;
        self.s.pos[p] = (to % SPACES) as u8;
        if to >= SPACES {
            self.s.cash[p] += self.r.variant.salary(self.r, &mut self.s, p, to == SPACES);
            self.s.check_win(self.r);
        }
    }

    /// Moves backward. Passing GO pays nothing, landing on it does.
    fn back_up(&mut self, p: usize, steps: usize) {
        self.s.pos[p] = ((self.s.pos[p] as usize + SPACES - steps) % SPACES) as u8;
        if self.s.pos[p] == 0 {
            self.s.cash[p] += self.r.variant.salary(self.r, &mut self.s, p, true);
            self.s.check_win(self.r);
        }
    }

    /// Takes a payment, forced sales and all. Trading is still open to the debtor.
    pub fn charge(&mut self, p: usize, amount: i32, to: u8) {
        self.owe(p, amount, to, false);
    }

    fn owe(&mut self, p: usize, amount: i32, to: u8, repairs: bool) {
        if amount <= 0 || self.s.over() {
            return;
        }
        let amount = self.r.variant.owes(self, p, amount, to, repairs);
        if amount <= 0 || self.s.over() || !self.s.alive[p] {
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
        let had: Vec<usize> = self.s.owned(p).collect();
        let broke = self.s.settle(self.r);
        self.event(p, Event::Paid(amount, to));
        if broke {
            self.gone(p, had);
        }
    }

    fn gone(&mut self, p: usize, had: Vec<usize>) {
        self.event(p, Event::Broke);
        if self.r.variant.heir(self.r, &self.s) == Heir::Auction {
            for sp in had {
                if self.s.over() {
                    return;
                }
                let from = self.s.after(p);
                self.sell_off(from, sp, 10);
            }
        }
    }

    /// `p` gives up. The bank takes their cash and houses.
    pub fn quit(&mut self, p: usize) {
        for g in 0..self.r.groups.len() {
            while let Some(sp) = self.s.sell_spot(self.r, p, g) {
                self.s.sell(self.r, sp);
            }
        }
        let had: Vec<usize> = self.s.owned(p).collect();
        self.s.cash[p] = 0;
        self.s.bankrupt(self.r, p, NONE);
        self.s.check_win(self.r);
        self.gone(p, had);
    }

    pub fn land(&mut self, p: usize, dice: i32, card: Option<Card>) {
        if self.s.over() {
            return;
        }
        let r = self.r;
        r.variant.arrives(self, p);
        if self.s.over() {
            return;
        }
        let sp = self.s.pos[p] as usize;
        let b = &r.board[sp];
        self.bought = false;
        self.event(p, Event::Landed(sp));
        let pot = if r.variant.pot(r, &self.s) { POT } else { NONE };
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
                NONE => self.offer_deed(p, sp),
                o if o as usize == p || self.s.mort[sp] || !r.variant.collects(&self.s, o as usize) => {}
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
        self.s.check_win(r);
        // A card that moved them already did this where they ended up.
        if !self.s.over() && self.s.alive[p] && self.s.pos[p] as usize == sp {
            r.variant.landed(self, p, dice);
        }
    }

    /// Buy it or not, with an auction if those are on.
    pub fn offer_deed(&mut self, p: usize, sp: usize) {
        let r = self.r;
        options::buy(r, &self.s, p, sp, &mut self.opts);
        r.variant.notices(r, &self.s, p, &mut self.opts);
        if self.buy_for(p, sp) {
            self.bought = true;
            return;
        }
        if matches!(self.ask(p, false), Act::Decline(_)) && r.variant.auctions(r, &self.s) {
            self.sell_off(p, sp, r.variant.auction_from(r, sp));
        }
        self.bought = self.s.owns(p, sp);
    }

    /// "Pay me $350 and I'll buy it for you." Whoever landed buys the deed and
    /// hands it over, if both like that better than what they'd do alone.
    fn buy_for(&mut self, p: usize, sp: usize) -> bool {
        let r = self.r;
        if !r.allows(TradeItem::Property) || !r.allows(TradeItem::Cash) || self.s.players().count() < 3 {
            return false;
        }
        let mut t = self.s;
        t.cash[p] -= r.board[sp].price;
        t.owner[sp] = p as u8;
        let Some(net) = self.agents[p].net() else { return false };
        let see = |s: &State, me: usize| r.variant.seen(s, me);
        let seen = see(&t, p);
        let alone = self.opts.iter().map(|o| guess(&net, r, &see(&o.state, p))).max_by(|a, b| a[p].total_cmp(&b[p])).unwrap();
        let mut best: Option<(f32, Deal)> = None;
        for q in self.s.players().filter(|&q| q != p) {
            let deal = Deal::EMPTY.send(sp, p, q);
            if let Some((gain, pay)) = fee(&net, r, &seen, &alone, &deal, p, q, r.board[sp].price, (-seen.cash[p]).max(0))
                && best.as_ref().is_none_or(|b| gain > b.0)
            {
                best = Some((gain, deal.pay(q, p, pay)));
            }
        }
        let Some((_, deal)) = best else { return false };
        let q = deal.to[sp] as usize;
        let after = deal.apply(r, &t).unwrap();
        // The buyer checks it with their own net.
        let Some(theirs) = self.agents[q].net() else { return false };
        let alone = self.opts.iter().map(|o| guess(&theirs, r, &see(&o.state, q))).max_by(|a, b| a[p].total_cmp(&b[p])).unwrap();
        if guess(&theirs, r, &see(&after, q))[q] - alone[q] < EDGE {
            return false;
        }
        self.event(p, Event::BuysFor(&deal));
        self.s = after;
        self.tally.deals += 1;
        self.event(p, Event::Deal(&deal));
        self.s.check_win(r);
        true
    }

    /// Auctions a deed off, starting with `p`.
    fn sell_off(&mut self, p: usize, sp: usize, from: i32) {
        let give = |t: &mut State, w: usize| t.owner[sp] = w as u8;
        self.auction(p, from, &give, &|bid| bid.map_or(Act::PassBid(sp), |b| Act::Bid(sp, b)));
    }

    /// Goes around from `p` until nobody bids higher. `give` hands the winner
    /// the prize, `act` names a bid or a pass. Returns who won.
    pub fn auction(&mut self, p: usize, from: i32, give: &dyn Fn(&mut State, usize), act: &dyn Fn(Option<i32>) -> Act) -> Option<usize> {
        let mut live = self.s.alive;
        let mut lead: Option<(usize, i32)> = None;
        let mut q = p;
        let sold = |s: &State, w: Option<(usize, i32)>| {
            let mut t = *s;
            if let Some((w, bid)) = w {
                give(&mut t, w);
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
                self.opts.push(Opt::new(act(None), sold(&self.s, lead)));
                let price = lead.map_or(from - 10, |l| l.1);
                let mut bids = vec![];
                for up in [10, 50] {
                    let bid = price + up;
                    if bid <= self.s.cash[q] {
                        bids.push(bid);
                        self.opts.push(Opt::new(act(Some(bid)), sold(&self.s, Some((q, bid)))));
                    }
                }
                match self.choose(q, false) {
                    0 => live[q] = false,
                    i => lead = Some((q, bids[i - 1])),
                }
            }
            q = (q + 1) % self.s.np as usize;
        }
        self.s = sold(&self.s, lead);
        self.s.check_win(self.r);
        lead.map(|l| l.0)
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
            self.owe(p, due, pot, true);
        }
    }
}
