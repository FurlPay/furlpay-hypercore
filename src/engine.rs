//! The matching engine: a deterministic state machine per market.
//!
//! # Contract
//!
//! `Engine::apply` is a pure function of `(state, command)`. It reads no
//! clock, performs no I/O, and consults no randomness. Given the same command
//! sequence, two engines must produce identical event sequences. Every
//! non-deterministic input a caller needs (sequence numbers, order ids) is
//! carried inside the command or derived from counters that are themselves
//! part of the replayed state.
//!
//! # Matching rule
//!
//! Strict price-time priority. A taker walks the opposite side from the best
//! price outward, filling the oldest order at each level first, until either
//! its quantity is exhausted or the next price would be worse than its limit.
//!
//! Trades execute at the **maker's** price. The maker committed capital and
//! accepted the risk of resting; the taker receives the improvement. Reversing
//! this would make resting orders systematically unprofitable and empty the
//! book.
//!
//! # Why no crossing is possible
//!
//! After `apply` returns, the book must never be crossed. This is enforced by
//! construction: an incoming order is matched against the opposite side before
//! it is rested, and it only rests if it could not trade. The `check_invariants`
//! method asserts this, and the property tests exercise it under random order
//! flow.

use crate::book::HalfBook;
use crate::order::{CancelReason, Command, Event, Fill, NewOrder, RejectReason, ReplaceOrder};
use crate::types::{
    AccountId, ClientOrderId, MarketId, OrderId, Price, Quantity, Side, TimeInForce,
};
use std::collections::HashMap;

/// Immutable-per-order data, kept out of the price levels to keep the matching
/// path's working set small.
#[derive(Debug, Clone, Copy)]
struct OrderMeta {
    account: AccountId,
    client_order_id: ClientOrderId,
    side: Side,
    /// The limit price the order was submitted at. For a resting order this
    /// equals the level price; retained so a replace can tell whether the
    /// price actually moved.
    limit_price: Price,
    reduce_only: bool,
}

/// Engine configuration for a single market.
#[derive(Debug, Clone, Copy)]
pub struct MarketConfig {
    pub market: MarketId,
    /// Reject orders larger than this. A hard ceiling is the cheapest defence
    /// against a fat-finger order sweeping an entire book.
    pub max_order_quantity: u64,
    /// Reject prices above this. Bounds the price axis so a malformed order
    /// cannot create an absurd level.
    pub max_price: u64,
}

impl MarketConfig {
    pub fn new(market: MarketId) -> Self {
        Self {
            market,
            max_order_quantity: u64::MAX,
            max_price: u64::MAX,
        }
    }
}

/// Per-market matching engine.
#[derive(Debug)]
pub struct Engine {
    config: MarketConfig,
    bids: HalfBook,
    asks: HalfBook,
    meta: HashMap<OrderId, OrderMeta>,
    /// Maps `(client, client_order_id)` to the live order id, so a retried
    /// submission is detected rather than duplicated.
    client_index: HashMap<(AccountId, ClientOrderId), OrderId>,
    /// Authoritative position per account, pushed in by the ledger so that
    /// `reduce_only` can be enforced without the engine owning position logic.
    positions: HashMap<AccountId, i64>,
    next_order_id: u64,
    next_sequence: u64,
    /// Running totals, used by tests and by the metrics endpoint.
    total_orders_accepted: u64,
    total_orders_rejected: u64,
    total_fills: u64,
    total_volume: u64,
}

impl Engine {
    pub fn new(config: MarketConfig) -> Self {
        Self {
            config,
            bids: HalfBook::new(Side::Bid),
            asks: HalfBook::new(Side::Ask),
            meta: HashMap::new(),
            client_index: HashMap::new(),
            positions: HashMap::new(),
            next_order_id: 1,
            next_sequence: 0,
            total_orders_accepted: 0,
            total_orders_rejected: 0,
            total_fills: 0,
            total_volume: 0,
        }
    }

    #[inline]
    pub fn market(&self) -> MarketId {
        self.config.market
    }

    #[inline]
    pub fn best_bid(&self) -> Option<Price> {
        self.bids.best()
    }

    #[inline]
    pub fn best_ask(&self) -> Option<Price> {
        self.asks.best()
    }

    /// Mid price in ticks, if both sides are present.
    ///
    /// Integer division truncates. A caller that needs sub-tick precision
    /// should use the two best prices directly rather than this helper.
    pub fn mid_price(&self) -> Option<Price> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some(Price((b.ticks() + a.ticks()) / 2)),
            _ => None,
        }
    }

    /// The spread in ticks, if both sides are present.
    pub fn spread(&self) -> Option<u64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some(a.ticks().saturating_sub(b.ticks())),
            _ => None,
        }
    }

    #[inline]
    pub fn bid_depth(&self) -> usize {
        self.bids.resting_count()
    }

    #[inline]
    pub fn ask_depth(&self) -> usize {
        self.asks.resting_count()
    }

    #[inline]
    pub fn stats(&self) -> EngineStats {
        EngineStats {
            accepted: self.total_orders_accepted,
            rejected: self.total_orders_rejected,
            fills: self.total_fills,
            volume: self.total_volume,
            resting_bids: self.bids.resting_count(),
            resting_asks: self.asks.resting_count(),
        }
    }

    /// Whether `side` would reduce the account's position given that its
    /// current position is `position`.
    ///
    /// A position is signed: positive is long, negative is short, zero is flat.
    /// A `Bid` reduces only when the account is short; an `Ask` reduces only
    /// when it is long. At flat, neither side reduces — opening a position is
    /// never a reduction, and a reduce-only order at flat must be rejected
    /// rather than silently opening the very exposure it was meant to cap.
    #[inline]
    fn reduces_position(side: Side, position: i64) -> bool {
        match side {
            Side::Bid => position < 0,
            Side::Ask => position > 0,
        }
    }

    /// Register an account's position so `reduce_only` can be enforced.
    ///
    /// The engine does not compute positions itself — that is the ledger's job,
    /// and duplicating it here would create two sources of truth. Instead the
    /// ledger pushes the authoritative position in before a command is applied.
    /// An account with no registered position is treated as flat.
    pub fn set_position(&mut self, account: AccountId, position: i64) {
        self.positions.insert(account, position);
    }

    #[inline]
    pub fn position(&self, account: AccountId) -> i64 {
        self.positions.get(&account).copied().unwrap_or(0)
    }

    #[inline]
    fn half(&self, side: Side) -> &HalfBook {
        match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        }
    }

    #[inline]
    fn half_mut(&mut self, side: Side) -> &mut HalfBook {
        match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        }
    }

    /// Apply a command, returning the events it produced.
    ///
    /// The returned vector is the authoritative record of what happened. It is
    /// never empty for a `New` command: either the order was accepted (and
    /// possibly filled, rested or cancelled) or it was rejected.
    pub fn apply(&mut self, cmd: Command) -> Vec<Event> {
        match cmd {
            Command::New(o) => self.apply_new(o),
            Command::Cancel { order_id, .. } => self.apply_cancel(order_id),
            Command::CancelByClientId {
                client,
                client_order_id,
                ..
            } => match self.client_index.get(&(client, client_order_id)) {
                Some(id) => {
                    let id = *id;
                    self.apply_cancel(id)
                }
                None => vec![Event::Rejected {
                    client,
                    client_order_id,
                    reason: RejectReason::UnknownOrder,
                }],
            },
            Command::Replace(r) => self.apply_replace(r),
        }
    }

    fn reject(&mut self, o: &NewOrder, reason: RejectReason) -> Vec<Event> {
        self.total_orders_rejected += 1;
        vec![Event::Rejected {
            client: o.client,
            client_order_id: o.client_order_id,
            reason,
        }]
    }

    fn apply_new(&mut self, o: NewOrder) -> Vec<Event> {
        // --- Validation. Every check happens before any state change, so a
        // rejected order leaves the engine byte-identical to before.
        if o.quantity.is_zero() {
            return self.reject(&o, RejectReason::ZeroQuantity);
        }
        if o.price == Price::ZERO {
            return self.reject(&o, RejectReason::ZeroPrice);
        }
        if o.quantity.lots() > self.config.max_order_quantity {
            return self.reject(&o, RejectReason::ExceedsMaxOrderSize);
        }
        if o.price.ticks() > self.config.max_price {
            return self.reject(&o, RejectReason::ExceedsMaxOrderSize);
        }
        if self
            .client_index
            .contains_key(&(o.client, o.client_order_id))
        {
            return self.reject(&o, RejectReason::DuplicateClientOrderId);
        }

        // Reduce-only orders must actually reduce. Checked against the
        // position the ledger supplied, before any state change.
        if o.reduce_only && !Self::reduces_position(o.side, self.position(o.client)) {
            return self.reject(&o, RejectReason::WouldIncreaseExposure);
        }

        // Post-only orders that would cross are rejected before they get an
        // id, so they never appear as a phantom fill in the log.
        if o.tif == TimeInForce::AddLiquidityOnly {
            if let Some(best) = self.half(o.side.opposite()).best() {
                let would_cross = match o.side {
                    Side::Bid => o.price >= best,
                    Side::Ask => o.price <= best,
                };
                if would_cross {
                    return self.reject(&o, RejectReason::WouldTakeLiquidity);
                }
            }
        }

        let order_id = OrderId(self.next_order_id);
        let sequence = self.next_sequence;
        self.next_order_id += 1;
        self.next_sequence += 1;
        self.total_orders_accepted += 1;

        self.meta.insert(
            order_id,
            OrderMeta {
                account: o.client,
                client_order_id: o.client_order_id,
                side: o.side,
                limit_price: o.price,
                reduce_only: o.reduce_only,
            },
        );
        self.client_index
            .insert((o.client, o.client_order_id), order_id);

        let mut events = vec![Event::Accepted {
            order_id,
            client: o.client,
            client_order_id: o.client_order_id,
            side: o.side,
            price: o.price,
            quantity: o.quantity,
        }];

        let (fills, remaining) = self.match_order(order_id, o.client, o.side, o.price, o.quantity);
        events.extend(fills);

        if remaining.is_zero() {
            events.push(Event::Completed { order_id });
            // Nothing rests, so the client index entry would leak.
            self.release_order(order_id, o.client, o.client_order_id);
            return events;
        }

        match o.tif {
            TimeInForce::ImmediateOrCancel => {
                events.push(Event::Cancelled {
                    order_id,
                    remaining,
                    reason: CancelReason::ImmediateOrCancelRemainder,
                });
                self.release_order(order_id, o.client, o.client_order_id);
            }
            TimeInForce::GoodTilCancel | TimeInForce::AddLiquidityOnly => {
                self.half_mut(o.side).rest(
                    o.price,
                    crate::book::RestingOrder {
                        id: order_id,
                        remaining,
                        sequence,
                    },
                );
                events.push(Event::Rested {
                    order_id,
                    side: o.side,
                    price: o.price,
                    remaining,
                });
            }
        }

        events
    }

    /// Walk the opposite side, producing fills, and return whatever quantity
    /// could not be matched.
    fn match_order(
        &mut self,
        taker_id: OrderId,
        taker_account: AccountId,
        taker_side: Side,
        limit: Price,
        mut remaining: Quantity,
    ) -> (Vec<Event>, Quantity) {
        let mut events = Vec::new();
        let opposite = taker_side.opposite();

        // Snapshot the best price each iteration. `levels_best_first` would
        // allocate per call, so the hot loop asks for `best()` directly and
        // re-reads it after every level is exhausted.
        while !remaining.is_zero() {
            let Some(best) = self.half(opposite).best() else {
                break;
            };

            // Price check against the taker's limit.
            let crosses = match taker_side {
                Side::Bid => best <= limit,
                Side::Ask => best >= limit,
            };
            if !crosses {
                break;
            }

            // Fill the front of this level, oldest order first.
            loop {
                if remaining.is_zero() {
                    break;
                }
                let Some(level) = self.half(opposite).level(best) else {
                    break;
                };
                let Some(front) = level.front() else {
                    break;
                };

                let maker_id = front.id;
                let maker_remaining = front.remaining;
                let Some(&maker_meta) = self.meta.get(&maker_id) else {
                    // Should be unreachable: a resting order always has meta.
                    // Breaking rather than panicking keeps the shard alive;
                    // `check_invariants` will surface it.
                    break;
                };

                let fill_qty = if maker_remaining <= remaining {
                    maker_remaining
                } else {
                    remaining
                };

                // A resting reduce-only order can still over-fill: the
                // position it was reducing may have been closed by something
                // else while it rested. When that happens the order is
                // cancelled rather than allowed to flip the position, which is
                // exactly the exposure `reduce_only` exists to prevent.
                if maker_meta.reduce_only
                    && !Self::reduces_position(taker_side, self.position(maker_meta.account))
                {
                    let removed = self.half_mut(opposite).cancel(maker_id);
                    if let Some(removed) = removed {
                        events.push(Event::Cancelled {
                            order_id: maker_id,
                            remaining: removed.remaining,
                            reason: CancelReason::ReduceOnlyViolation,
                        });
                    }
                    self.release_order(maker_id, maker_meta.account, maker_meta.client_order_id);
                    continue;
                }

                let fill = Fill {
                    maker_order_id: maker_id,
                    maker_account: maker_meta.account,
                    taker_order_id: taker_id,
                    taker_account,
                    price: best,
                    quantity: fill_qty,
                    taker_side,
                };

                self.total_fills += 1;
                self.total_volume = self
                    .total_volume
                    .saturating_add(fill_qty.lots().saturating_mul(best.ticks()));

                let maker_exhausted = self.half_mut(opposite).reduce_front(best, fill_qty);
                remaining = remaining.saturating_sub(fill_qty);
                events.push(Event::Filled(fill));

                if maker_exhausted {
                    events.push(Event::Completed { order_id: maker_id });
                    self.release_order(maker_id, maker_meta.account, maker_meta.client_order_id);
                    // Move to the next level.
                    break;
                }
            }
        }

        (events, remaining)
    }

    fn apply_cancel(&mut self, order_id: OrderId) -> Vec<Event> {
        let Some(meta) = self.meta.get(&order_id).copied() else {
            return vec![Event::Rejected {
                client: AccountId(0),
                client_order_id: ClientOrderId(0),
                reason: RejectReason::UnknownOrder,
            }];
        };

        let Some(removed) = self.half_mut(meta.side).cancel(order_id) else {
            return vec![Event::Rejected {
                client: meta.account,
                client_order_id: meta.client_order_id,
                reason: RejectReason::UnknownOrder,
            }];
        };

        self.release_order(order_id, meta.account, meta.client_order_id);
        vec![Event::Cancelled {
            order_id,
            remaining: removed.remaining,
            reason: CancelReason::UserCancelled,
        }]
    }

    fn apply_replace(&mut self, r: ReplaceOrder) -> Vec<Event> {
        let Some(meta) = self.meta.get(&r.order_id).copied() else {
            return vec![Event::Rejected {
                client: AccountId(0),
                client_order_id: ClientOrderId(0),
                reason: RejectReason::UnknownOrder,
            }];
        };

        if r.quantity.is_zero() {
            return vec![Event::Rejected {
                client: meta.account,
                client_order_id: meta.client_order_id,
                reason: RejectReason::ZeroQuantity,
            }];
        }
        if r.price == Price::ZERO {
            return vec![Event::Rejected {
                client: meta.account,
                client_order_id: meta.client_order_id,
                reason: RejectReason::ZeroPrice,
            }];
        }

        // Same price: keep queue priority by updating in place. This is the
        // behaviour market makers depend on — a size reduction must not send
        // them to the back of the queue. Increasing size at the same price
        // does not gain priority either, but it is still an improvement over
        // the order's own position, so it stays put as well.
        //
        // Only a size *reduction* is safe to apply in place without re-running
        // the match: an increase at the same price cannot cross, because the
        // order was already resting uncrossed and the price has not moved.
        if r.price == meta.limit_price {
            let current = self
                .half(meta.side)
                .level(r.price)
                .and_then(|l| l.remaining_of(r.order_id));

            if let Some(_current) = current {
                let applied = self
                    .half_mut(meta.side)
                    .level_mut(r.price)
                    .map(|l| l.set_size_preserving_position(r.order_id, r.quantity))
                    .unwrap_or(false);

                if applied {
                    self.meta.insert(
                        r.order_id,
                        OrderMeta {
                            limit_price: r.price,
                            ..meta
                        },
                    );
                    // The order keeps its queue position and stays live. The
                    // event reports the new remaining size so a risk module
                    // can adjust its reservation by the delta.
                    return vec![Event::Rested {
                        order_id: r.order_id,
                        side: meta.side,
                        price: r.price,
                        remaining: r.quantity,
                    }];
                }
            }
        }

        // Price moved, or the order could not be located at its level: lose
        // queue priority, which is correct — the order is now a different
        // economic proposition.
        self.replace_restage(r, meta)
    }

    /// Cancel-and-replace via the normal resting path.
    fn replace_restage(&mut self, r: ReplaceOrder, meta: OrderMeta) -> Vec<Event> {
        let mut events = Vec::new();

        if let Some(removed) = self.half_mut(meta.side).cancel(r.order_id) {
            events.push(Event::Cancelled {
                order_id: r.order_id,
                remaining: removed.remaining,
                reason: CancelReason::Replaced,
            });
        }

        let sequence = self.next_sequence;
        self.next_sequence += 1;

        // Re-match the replaced order against the book at its new price. This
        // is what makes replace safe: the new order cannot rest crossed.
        let (fills, remaining) =
            self.match_order(r.order_id, meta.account, meta.side, r.price, r.quantity);
        events.extend(fills);

        self.meta.insert(
            r.order_id,
            OrderMeta {
                limit_price: r.price,
                ..meta
            },
        );

        if remaining.is_zero() {
            events.push(Event::Completed {
                order_id: r.order_id,
            });
            self.release_order(r.order_id, meta.account, meta.client_order_id);
        } else {
            self.half_mut(meta.side).rest(
                r.price,
                crate::book::RestingOrder {
                    id: r.order_id,
                    remaining,
                    sequence,
                },
            );
            events.push(Event::Rested {
                order_id: r.order_id,
                side: meta.side,
                price: r.price,
                remaining,
            });
        }

        events
    }

    /// Drop all bookkeeping for an order that is no longer live.
    fn release_order(&mut self, id: OrderId, account: AccountId, client_order_id: ClientOrderId) {
        self.meta.remove(&id);
        self.client_index.remove(&(account, client_order_id));
    }

    /// Full invariant check. O(n) and intended for tests, assertions and
    /// post-replay verification — never on the matching path.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.bids.check_invariants()?;
        self.asks.check_invariants()?;

        if let (Some(b), Some(a)) = (self.best_bid(), self.best_ask()) {
            if b >= a {
                return Err(format!("book is crossed: best bid {} >= best ask {}", b, a));
            }
        }

        // Every resting order must have metadata, and vice versa.
        let mut resting = 0usize;
        for (_, level) in self.bids.levels_best_first() {
            for o in level.iter() {
                if !self.meta.contains_key(&o.id) {
                    return Err(format!("resting bid {} has no metadata", o.id.0));
                }
                resting += 1;
            }
        }
        for (_, level) in self.asks.levels_best_first() {
            for o in level.iter() {
                if !self.meta.contains_key(&o.id) {
                    return Err(format!("resting ask {} has no metadata", o.id.0));
                }
                resting += 1;
            }
        }
        if resting != self.meta.len() {
            return Err(format!(
                "{} orders resting but {} metadata entries",
                resting,
                self.meta.len()
            ));
        }
        if resting != self.client_index.len() {
            return Err(format!(
                "{} orders resting but {} client index entries",
                resting,
                self.client_index.len()
            ));
        }
        Ok(())
    }

    /// Snapshot of the top `depth` levels per side, best first.
    ///
    /// Returns `(price, total_size)` pairs. This is the L2 view.
    pub fn l2_snapshot(&self, depth: usize) -> L2Book {
        let bids = self
            .bids
            .levels_best_first()
            .into_iter()
            .take(depth)
            .map(|(p, l)| (p, l.total_size()))
            .collect();
        let asks = self
            .asks
            .levels_best_first()
            .into_iter()
            .take(depth)
            .map(|(p, l)| (p, l.total_size()))
            .collect();
        (bids, asks)
    }

    /// L3 view: every order id at every level, best first.
    pub fn l3_snapshot(&self, depth: usize) -> L3Book {
        let bids = self
            .bids
            .levels_best_first()
            .into_iter()
            .take(depth)
            .map(|(p, l)| (p, l.iter().map(|o| o.id).collect()))
            .collect();
        let asks = self
            .asks
            .levels_best_first()
            .into_iter()
            .take(depth)
            .map(|(p, l)| (p, l.iter().map(|o| o.id).collect()))
            .collect();
        (bids, asks)
    }

    /// L4 view: every order with its full remaining size, best first.
    pub fn l4_snapshot(&self, depth: usize) -> L4Book {
        let bids = self
            .bids
            .levels_best_first()
            .into_iter()
            .take(depth)
            .map(|(p, l)| (p, l.iter().map(|o| (o.id, o.remaining)).collect()))
            .collect();
        let asks = self
            .asks
            .levels_best_first()
            .into_iter()
            .take(depth)
            .map(|(p, l)| (p, l.iter().map(|o| (o.id, o.remaining)).collect()))
            .collect();
        (bids, asks)
    }
}

/// Engine counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngineStats {
    pub accepted: u64,
    pub rejected: u64,
    pub fills: u64,
    /// Sum of `price * quantity` over all fills, in tick-lots.
    pub volume: u64,
    pub resting_bids: usize,
    pub resting_asks: usize,
}

/// One aggregated price level: `(price, total size)`.
pub type L2Level = (Price, Quantity);
/// One level's order ids, oldest first.
pub type L3Level = (Price, Vec<OrderId>);
/// One level's orders with their remaining sizes, oldest first.
pub type L4Level = (Price, Vec<(OrderId, Quantity)>);

/// A two-sided book view: `(bids, asks)`, each best price first.
pub type L2Book = (Vec<L2Level>, Vec<L2Level>);
pub type L3Book = (Vec<L3Level>, Vec<L3Level>);
pub type L4Book = (Vec<L4Level>, Vec<L4Level>);

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MarketConfig {
        MarketConfig::new(MarketId(1))
    }

    fn order(side: Side, price: u64, qty: u64, cid: u128) -> NewOrder {
        NewOrder {
            market: MarketId(1),
            client: AccountId(cid as u64),
            client_order_id: ClientOrderId(cid),
            side,
            price: Price(price),
            quantity: Quantity(qty),
            tif: TimeInForce::GoodTilCancel,
            reduce_only: false,
        }
    }

    #[test]
    fn resting_orders_do_not_cross() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Bid, 100, 10, 1)));
        e.apply(Command::New(order(Side::Ask, 101, 10, 2)));
        assert_eq!(e.best_bid(), Some(Price(100)));
        assert_eq!(e.best_ask(), Some(Price(101)));
        e.check_invariants().unwrap();
    }

    #[test]
    fn crossing_order_fills_at_maker_price() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 100, 10, 1)));
        // Taker bids 105, should pay 100 (maker's price), not 105.
        let events = e.apply(Command::New(order(Side::Bid, 105, 10, 2)));
        let fill = events
            .iter()
            .find_map(|ev| match ev {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .expect("expected a fill");
        assert_eq!(fill.price, Price(100), "taker must not pay its own limit");
        assert_eq!(fill.quantity, Quantity(10));
        assert!(e.best_ask().is_none());
    }

    #[test]
    fn partial_fill_leaves_remainder_resting() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 100, 4, 1)));
        e.apply(Command::New(order(Side::Bid, 100, 10, 2)));
        assert_eq!(e.best_bid(), Some(Price(100)));
        assert_eq!(e.bid_depth(), 1);
        e.check_invariants().unwrap();
    }

    #[test]
    fn ioc_cancels_the_remainder() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 100, 4, 1)));
        let mut o = order(Side::Bid, 100, 10, 2);
        o.tif = TimeInForce::ImmediateOrCancel;
        let events = e.apply(Command::New(o));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Cancelled {
                reason: CancelReason::ImmediateOrCancelRemainder,
                ..
            }
        )));
        assert_eq!(e.best_bid(), None, "IOC remainder must not rest");
    }

    #[test]
    fn post_only_rejected_when_it_would_cross() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 100, 10, 1)));
        let mut o = order(Side::Bid, 100, 10, 2);
        o.tif = TimeInForce::AddLiquidityOnly;
        let events = e.apply(Command::New(o));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::WouldTakeLiquidity,
                ..
            }
        )));
        assert_eq!(
            e.best_ask(),
            Some(Price(100)),
            "maker must remain untouched"
        );
    }

    #[test]
    fn post_only_rests_when_it_would_not_cross() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 101, 10, 1)));
        let mut o = order(Side::Bid, 100, 10, 2);
        o.tif = TimeInForce::AddLiquidityOnly;
        e.apply(Command::New(o));
        assert_eq!(e.best_bid(), Some(Price(100)));
    }

    #[test]
    fn duplicate_client_order_id_is_rejected() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Bid, 100, 10, 7)));
        let events = e.apply(Command::New(order(Side::Bid, 100, 10, 7)));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::DuplicateClientOrderId,
                ..
            }
        )));
        assert_eq!(e.bid_depth(), 1, "retry must not create a second order");
    }

    #[test]
    fn cancel_removes_order_and_frees_client_id() {
        let mut e = Engine::new(cfg());
        let ev = e.apply(Command::New(order(Side::Bid, 100, 10, 1)));
        let id = match ev[0] {
            Event::Accepted { order_id, .. } => order_id,
            _ => panic!("expected accept"),
        };
        e.apply(Command::Cancel {
            market: MarketId(1),
            order_id: id,
        });
        assert_eq!(e.bid_depth(), 0);
        // Same client id can be reused after cancel.
        e.apply(Command::New(order(Side::Bid, 100, 10, 1)));
        assert_eq!(e.bid_depth(), 1);
    }

    #[test]
    fn price_time_priority_is_respected() {
        let mut e = Engine::new(cfg());
        // Two makers at the same price; the earlier one must fill first.
        e.apply(Command::New(order(Side::Ask, 100, 5, 1)));
        e.apply(Command::New(order(Side::Ask, 100, 5, 2)));
        let events = e.apply(Command::New(order(Side::Bid, 100, 5, 3)));
        let fill = events
            .iter()
            .find_map(|ev| match ev {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .unwrap();
        assert_eq!(fill.maker_account, AccountId(1), "older order fills first");
    }

    #[test]
    fn better_price_fills_before_older_price() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 101, 5, 1))); // older, worse
        e.apply(Command::New(order(Side::Ask, 100, 5, 2))); // newer, better
        let events = e.apply(Command::New(order(Side::Bid, 101, 5, 3)));
        let fill = events
            .iter()
            .find_map(|ev| match ev {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .unwrap();
        assert_eq!(fill.price, Price(100), "price priority beats time priority");
        assert_eq!(fill.maker_account, AccountId(2));
    }

    #[test]
    fn sweeps_multiple_levels() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 100, 2, 1)));
        e.apply(Command::New(order(Side::Ask, 101, 2, 2)));
        e.apply(Command::New(order(Side::Ask, 102, 2, 3)));
        let events = e.apply(Command::New(order(Side::Bid, 102, 6, 4)));
        let fills: Vec<_> = events
            .iter()
            .filter_map(|ev| match ev {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .collect();
        assert_eq!(fills.len(), 3);
        assert_eq!(fills[0].price, Price(100));
        assert_eq!(fills[1].price, Price(101));
        assert_eq!(fills[2].price, Price(102));
        assert_eq!(e.ask_depth(), 0);
    }

    #[test]
    fn zero_quantity_rejected() {
        let mut e = Engine::new(cfg());
        let events = e.apply(Command::New(order(Side::Bid, 100, 0, 1)));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::ZeroQuantity,
                ..
            }
        )));
    }

    #[test]
    fn zero_price_rejected() {
        let mut e = Engine::new(cfg());
        let events = e.apply(Command::New(order(Side::Bid, 0, 10, 1)));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::ZeroPrice,
                ..
            }
        )));
    }

    #[test]
    fn max_order_size_enforced() {
        let mut e = Engine::new(MarketConfig {
            market: MarketId(1),
            max_order_quantity: 100,
            max_price: u64::MAX,
        });
        let events = e.apply(Command::New(order(Side::Bid, 100, 101, 1)));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::ExceedsMaxOrderSize,
                ..
            }
        )));
    }

    #[test]
    fn replace_to_same_price_keeps_order_live() {
        let mut e = Engine::new(cfg());
        let ev = e.apply(Command::New(order(Side::Bid, 100, 10, 1)));
        let id = match ev[0] {
            Event::Accepted { order_id, .. } => order_id,
            _ => panic!(),
        };
        e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: id,
            price: Price(100),
            quantity: Quantity(5),
        }));
        let (bids, _) = e.l4_snapshot(1);
        assert_eq!(bids.len(), 1);
        assert_eq!(bids[0].1[0].1, Quantity(5));
        e.check_invariants().unwrap();
    }

    #[test]
    fn size_reduction_at_same_price_keeps_queue_priority() {
        // The point of in-place amend: a maker that reduces size must still be
        // first in line. If it were cancelled and re-rested it would be last,
        // and quoting would be strictly worse than not quoting.
        let mut e = Engine::new(cfg());
        let first = match e.apply(Command::New(order(Side::Ask, 100, 10, 1)))[0] {
            Event::Accepted { order_id, .. } => order_id,
            _ => panic!(),
        };
        e.apply(Command::New(order(Side::Ask, 100, 10, 2)));

        e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: first,
            price: Price(100),
            quantity: Quantity(4),
        }));

        let events = e.apply(Command::New(order(Side::Bid, 100, 4, 3)));
        let fill = events
            .iter()
            .find_map(|ev| match ev {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .expect("expected a fill");
        assert_eq!(
            fill.maker_order_id, first,
            "reduced order must still be at the front of the queue"
        );
        assert_eq!(fill.quantity, Quantity(4));
    }

    #[test]
    fn replace_to_new_price_loses_queue_priority() {
        let mut e = Engine::new(cfg());
        let first = match e.apply(Command::New(order(Side::Ask, 100, 10, 1)))[0] {
            Event::Accepted { order_id, .. } => order_id,
            _ => panic!(),
        };
        e.apply(Command::New(order(Side::Ask, 100, 10, 2)));

        // Move to the back of the same price level by repricing and returning.
        e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: first,
            price: Price(101),
            quantity: Quantity(10),
        }));
        e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: first,
            price: Price(100),
            quantity: Quantity(10),
        }));

        let events = e.apply(Command::New(order(Side::Bid, 100, 10, 3)));
        let fill = events
            .iter()
            .find_map(|ev| match ev {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            fill.maker_account,
            AccountId(2),
            "an order that moved price must go to the back"
        );
        e.check_invariants().unwrap();
    }

    #[test]
    fn replace_of_unknown_order_is_rejected() {
        let mut e = Engine::new(cfg());
        let events = e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: OrderId(9999),
            price: Price(100),
            quantity: Quantity(1),
        }));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::UnknownOrder,
                ..
            }
        )));
    }

    #[test]
    fn replace_with_zero_quantity_is_rejected() {
        let mut e = Engine::new(cfg());
        let id = match e.apply(Command::New(order(Side::Bid, 100, 10, 1)))[0] {
            Event::Accepted { order_id, .. } => order_id,
            _ => panic!(),
        };
        let events = e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: id,
            price: Price(100),
            quantity: Quantity(0),
        }));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::ZeroQuantity,
                ..
            }
        )));
        assert_eq!(e.bid_depth(), 1, "rejected replace must not touch the book");
    }

    #[test]
    fn replace_that_crosses_trades_instead_of_resting_crossed() {
        let mut e = Engine::new(cfg());
        let bid = match e.apply(Command::New(order(Side::Bid, 100, 10, 1)))[0] {
            Event::Accepted { order_id, .. } => order_id,
            _ => panic!(),
        };
        e.apply(Command::New(order(Side::Ask, 105, 5, 2)));

        // Reprice the bid up through the ask: it must trade, not rest crossed.
        let events = e.apply(Command::Replace(ReplaceOrder {
            market: MarketId(1),
            order_id: bid,
            price: Price(106),
            quantity: Quantity(10),
        }));
        assert!(events.iter().any(|ev| matches!(ev, Event::Filled(_))));
        assert!(e.best_ask().is_none(), "the ask should have been consumed");
        e.check_invariants().unwrap();
    }

    #[test]
    fn reduce_only_rejects_order_that_would_open_exposure() {
        let mut e = Engine::new(cfg());
        // Account 1 is flat, so neither side reduces.
        let mut o = order(Side::Bid, 100, 10, 1);
        o.reduce_only = true;
        let events = e.apply(Command::New(o));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::WouldIncreaseExposure,
                ..
            }
        )));
        assert_eq!(e.bid_depth(), 0);
    }

    #[test]
    fn reduce_only_accepts_order_that_closes_a_position() {
        let mut e = Engine::new(cfg());
        e.set_position(AccountId(1), -5); // short 5

        // Buying reduces a short.
        let mut o = order(Side::Bid, 100, 5, 1);
        o.reduce_only = true;
        let events = e.apply(Command::New(o));
        assert!(
            events.iter().any(|ev| matches!(ev, Event::Accepted { .. })),
            "a buy that closes a short must be accepted"
        );
        assert_eq!(e.bid_depth(), 1);
    }

    #[test]
    fn reduce_only_rejects_wrong_side_for_position() {
        let mut e = Engine::new(cfg());
        e.set_position(AccountId(1), -5); // short 5

        // Selling would extend the short, not reduce it.
        let mut o = order(Side::Ask, 100, 5, 1);
        o.reduce_only = true;
        let events = e.apply(Command::New(o));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::Rejected {
                reason: RejectReason::WouldIncreaseExposure,
                ..
            }
        )));
        assert_eq!(e.ask_depth(), 0);
    }

    #[test]
    fn reduce_only_is_ignored_when_flag_is_false() {
        let mut e = Engine::new(cfg());
        e.set_position(AccountId(1), -5);
        // Same order without the flag is a normal order and rests.
        let events = e.apply(Command::New(order(Side::Ask, 100, 5, 1)));
        assert!(events.iter().any(|ev| matches!(ev, Event::Accepted { .. })));
    }

    #[test]
    fn resting_reduce_only_is_cancelled_when_position_already_closed() {
        // A maker rests a reduce-only bid while short. Something else closes
        // the short. The resting order must not now fill and open a long.
        let mut e = Engine::new(cfg());
        e.set_position(AccountId(1), -5);
        let mut o = order(Side::Bid, 100, 5, 1);
        o.reduce_only = true;
        e.apply(Command::New(o));
        assert_eq!(e.bid_depth(), 1);

        // Position is now flat — the reduction already happened elsewhere.
        e.set_position(AccountId(1), 0);

        let events = e.apply(Command::New(order(Side::Ask, 100, 5, 2)));
        assert!(
            events.iter().any(|ev| matches!(
                ev,
                Event::Cancelled {
                    reason: CancelReason::ReduceOnlyViolation,
                    ..
                }
            )),
            "the stale reduce-only order must be cancelled, not filled"
        );
        assert!(
            !events.iter().any(|ev| matches!(ev, Event::Filled(_))),
            "no trade may occur against a reduce-only order that no longer reduces"
        );
        assert_eq!(e.bid_depth(), 0);
        e.check_invariants().unwrap();
    }

    #[test]
    fn l2_snapshot_aggregates_levels() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Bid, 100, 3, 1)));
        e.apply(Command::New(order(Side::Bid, 100, 4, 2)));
        e.apply(Command::New(order(Side::Bid, 99, 5, 3)));
        let (bids, _) = e.l2_snapshot(10);
        assert_eq!(bids[0], (Price(100), Quantity(7)));
        assert_eq!(bids[1], (Price(99), Quantity(5)));
    }

    #[test]
    fn stats_track_volume() {
        let mut e = Engine::new(cfg());
        e.apply(Command::New(order(Side::Ask, 100, 5, 1)));
        e.apply(Command::New(order(Side::Bid, 100, 5, 2)));
        let s = e.stats();
        assert_eq!(s.accepted, 2);
        assert_eq!(s.fills, 1);
        assert_eq!(s.volume, 500);
        assert_eq!(s.resting_asks, 0);
    }
}
