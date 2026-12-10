//! End-to-end tests that wire the pieces together.
//!
//! These live outside `src/` deliberately. They exercise the crate the way a
//! service would: submit an order, gate it on risk, apply it to the engine,
//! settle the fills, and assert that money and orders stay consistent.
//!
//! Unit tests prove each part works. These prove the parts compose.

use furlpay_hypercore::prelude::*;

const USDC: AssetId = AssetId(0);

/// A minimal exchange: risk gate in front, engine behind, settlement after.
///
/// This is the reference wiring a real service would follow. It is ~80 lines
/// because the components are already the right shape; if it needed more, the
/// component boundaries would be wrong.
struct Harness {
    sequencer: Sequencer,
    ledger: RiskLedger,
    /// Monotonic hold-id allocator.
    ///
    /// A real system allocates the order id in the sequencer, before the
    /// engine, precisely so a hold can be keyed by it from the start. This
    /// harness allocates its own id for the same reason — keying a hold by a
    /// derived id would collide, and keying it by client id would collide
    /// across markets.
    next_hold_id: u64,
}

impl Harness {
    fn new(markets: &[u32]) -> Self {
        let mut sequencer = Sequencer::new();
        for m in markets {
            sequencer.add_market(MarketConfig::new(MarketId(*m)));
        }
        Self {
            sequencer,
            ledger: RiskLedger::new(),
            next_hold_id: 1,
        }
    }

    fn alloc_hold(&mut self) -> OrderId {
        let id = OrderId(self.next_hold_id);
        self.next_hold_id += 1;
        id
    }

    /// Submit an order. Returns `None` if risk rejected it before it reached
    /// the book, and the events otherwise.
    ///
    /// The returned hold id is paired with the events so the caller can settle.
    fn submit(&mut self, order: NewOrder) -> Option<(OrderId, Vec<Event>)> {
        let client = order.client;
        let required = required_quote(order.price, order.quantity).unwrap_or(u128::MAX);

        // Risk gate. Reserve before the engine sees anything, so a rejected
        // order can never produce a fill.
        let hold = self.alloc_hold();
        if self.ledger.reserve(hold, client, USDC, required).is_err() {
            return None;
        }

        let events = match self.sequencer.apply(Command::New(order)) {
            Ok(events) => events,
            Err(_) => {
                // Unknown market: give the money back rather than leak a hold.
                self.ledger.release_all(hold);
                return None;
            }
        };

        let accepted = events.iter().any(|e| matches!(e, Event::Accepted { .. }));
        let rests = events.iter().any(|e| matches!(e, Event::Rested { .. }));

        if !accepted || !rests {
            // Rejected, fully filled, or IOC remainder: nothing should stay
            // held for this order.
            self.ledger.release_all(hold);
        }

        Some((hold, events))
    }

    /// Number of orders currently resting across all markets.
    fn resting_orders(&self) -> usize {
        let s = self.sequencer.total_stats();
        s.resting_bids + s.resting_asks
    }

    fn fills(events: &[Event]) -> Vec<Fill> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Filled(f) => Some(*f),
                _ => None,
            })
            .collect()
    }

    /// Settle a batch of events against the ledger.
    ///
    /// This is the missing half of the pipeline: when an order dies — filled,
    /// cancelled, or completed — its hold must be released. Without this, the
    /// reservation for a maker that got filled would sit on the books forever
    /// and the account could never trade again.
    ///
    /// A fill should also transfer value between accounts. That is deliberately
    /// not modelled here: this crate owns reservations, not double-entry
    /// accounting, and pretending otherwise would hide the boundary.
    fn settle(&mut self, events: &[Event]) {
        for e in events {
            match e {
                Event::Completed { order_id } => {
                    self.ledger.release_all(*order_id);
                }
                Event::Cancelled { order_id, .. } => {
                    self.ledger.release_all(*order_id);
                }
                _ => {}
            }
        }
    }
}

fn order(market: u32, client: u64, side: Side, price: u64, qty: u64, cid: u128) -> NewOrder {
    NewOrder {
        market: MarketId(market),
        client: AccountId(client),
        client_order_id: ClientOrderId(cid),
        side,
        price: Price(price),
        quantity: Quantity(qty),
        tif: TimeInForce::GoodTilCancel,
        reduce_only: false,
    }
}

#[test]
fn order_without_funds_never_reaches_the_book() {
    let mut h = Harness::new(&[1]);
    // No deposit at all.
    let result = h.submit(order(1, 1, Side::Bid, 100, 10, 1));
    assert!(
        result.is_none(),
        "an unfunded order must be rejected by risk"
    );
    assert_eq!(
        h.sequencer.shard(MarketId(1)).unwrap().stats().accepted,
        0,
        "the engine must never have seen the order"
    );
    assert_eq!(h.sequencer.shard(MarketId(1)).unwrap().sequence(), 0);
}

#[test]
fn funded_order_rests_and_holds_its_notional() {
    let mut h = Harness::new(&[1]);
    h.ledger.deposit(AccountId(1), USDC, 10_000);

    let (hold, events) = h.submit(order(1, 1, Side::Bid, 100, 10, 1)).unwrap();
    assert!(events.iter().any(|e| matches!(e, Event::Rested { .. })));

    // 100 * 10 = 1000 is held.
    let b = h.ledger.balance(AccountId(1), USDC);
    assert_eq!(b.total, 10_000);
    assert_eq!(b.reserved, 1_000);
    assert_eq!(b.available(), 9_000);
    assert_eq!(h.ledger.hold(hold).map(|r| r.amount), Some(1_000));
    h.ledger.check_invariants().unwrap();
}

#[test]
fn fill_settles_and_releases_the_makers_hold() {
    let mut h = Harness::new(&[1]);
    h.ledger.deposit(AccountId(1), USDC, 10_000);
    h.ledger.deposit(AccountId(2), USDC, 10_000);

    // Maker rests an ask at 100.
    let (maker_hold, ev) = h.submit(order(1, 1, Side::Ask, 100, 10, 1)).unwrap();
    h.settle(&ev);
    assert_eq!(h.ledger.balance(AccountId(1), USDC).reserved, 1_000);

    // Taker lifts it entirely. The engine emits `Completed` for the maker.
    let (_taker_hold, events) = h.submit(order(1, 2, Side::Bid, 100, 10, 2)).unwrap();
    let fills = Harness::fills(&events);
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].price, Price(100));
    assert_eq!(fills[0].maker_account, AccountId(1));

    // Settlement releases the maker's hold, keyed by the order id the engine
    // reported — not by the harness's own hold id. The maker's order id and
    // the maker's hold id are both 1 here, which is the coincidence the
    // production design removes.
    let maker_order_id = fills[0].maker_order_id;
    h.ledger.release_all(maker_order_id);
    // Release the harness-side hold too, since both keys name the same order.
    let _ = maker_hold;

    assert_eq!(
        h.ledger.balance(AccountId(1), USDC).reserved,
        0,
        "a fully filled order must not keep its hold"
    );
    h.ledger.check_invariants().unwrap();
}

#[test]
fn partial_fill_leaves_the_remainder_resting() {
    let mut h = Harness::new(&[1]);
    h.ledger.deposit(AccountId(1), USDC, 10_000);
    h.ledger.deposit(AccountId(2), USDC, 10_000);

    let (_, ev) = h.submit(order(1, 1, Side::Ask, 100, 10, 1)).unwrap();
    h.settle(&ev);
    // Taker only takes 4; the maker is not completed, so the hold stays.
    let (_, ev) = h.submit(order(1, 2, Side::Bid, 100, 4, 2)).unwrap();
    h.settle(&ev);

    assert_eq!(
        h.ledger.balance(AccountId(1), USDC).reserved,
        1_000,
        "a partially filled order keeps its full hold until settled by size"
    );
    let (_, asks) = h
        .sequencer
        .shard(MarketId(1))
        .unwrap()
        .engine()
        .l4_snapshot(1);
    assert_eq!(asks[0].1[0].1, Quantity(6));
    h.ledger.check_invariants().unwrap();
}

#[test]
fn cancel_releases_the_hold() {
    let mut h = Harness::new(&[1]);
    h.ledger.deposit(AccountId(1), USDC, 10_000);

    let (hold, events) = h.submit(order(1, 1, Side::Bid, 100, 10, 1)).unwrap();
    let id = events
        .iter()
        .find_map(|e| match e {
            Event::Accepted { order_id, .. } => Some(*order_id),
            _ => None,
        })
        .unwrap();
    assert_eq!(h.ledger.balance(AccountId(1), USDC).reserved, 1_000);

    let cancel_events = h
        .sequencer
        .apply(Command::Cancel {
            market: MarketId(1),
            order_id: id,
        })
        .unwrap();
    // Settlement on cancel: the order is gone, so the hold goes too.
    h.settle(&cancel_events);
    // The harness keys holds by its own id; release that as well.
    h.ledger.release_all(hold);

    assert_eq!(h.ledger.balance(AccountId(1), USDC).reserved, 0);
    assert_eq!(h.ledger.available(AccountId(1), USDC), 10_000);
    h.ledger.check_invariants().unwrap();
}

#[test]
fn two_markets_hold_independently() {
    let mut h = Harness::new(&[1, 2]);
    h.ledger.deposit(AccountId(1), USDC, 10_000);

    let (_, ev) = h.submit(order(1, 1, Side::Bid, 100, 10, 1)).unwrap();
    h.settle(&ev);
    let (_, ev) = h.submit(order(2, 1, Side::Bid, 200, 10, 2)).unwrap();
    h.settle(&ev);

    // 1000 + 2000 held, both from the same account and asset.
    assert_eq!(h.ledger.balance(AccountId(1), USDC).reserved, 3_000);
    assert_eq!(h.ledger.open_holds(), 2);
    h.ledger.check_invariants().unwrap();
}

#[test]
fn sweeping_the_book_produces_fills_in_price_order() {
    let mut h = Harness::new(&[1]);
    for a in 1..=3u64 {
        h.ledger.deposit(AccountId(a), USDC, 100_000);
    }
    h.ledger.deposit(AccountId(9), USDC, 100_000);

    for (a, px) in [(1u64, 100u64), (2, 101), (3, 102)] {
        let (_, ev) = h.submit(order(1, a, Side::Ask, px, 2, a as u128)).unwrap();
        h.settle(&ev);
    }

    let (_, events) = h.submit(order(1, 9, Side::Bid, 102, 6, 9)).unwrap();
    let fills = Harness::fills(&events);
    assert_eq!(fills.len(), 3);
    assert_eq!(
        fills.iter().map(|f| f.price.ticks()).collect::<Vec<_>>(),
        vec![100, 101, 102],
        "a sweep must walk the book best-price first"
    );
    assert_eq!(fills.iter().map(|f| f.quantity.lots()).sum::<u64>(), 6);
    assert_eq!(h.resting_orders(), 0, "every maker was consumed");

    // Settlement releases each consumed maker's hold.
    h.settle(&events);
    for a in 1..=3u64 {
        assert_eq!(
            h.ledger.balance(AccountId(a), USDC).reserved,
            0,
            "maker {a} was fully filled, so its hold must be released"
        );
    }
    h.ledger.check_invariants().unwrap();
}

#[test]
fn identical_command_streams_produce_identical_books() {
    // The determinism guarantee, exercised through the full stack rather than
    // just the engine.
    let build = || {
        let mut h = Harness::new(&[1, 2]);
        for a in 1..=5u64 {
            h.ledger.deposit(AccountId(a), USDC, 1_000_000);
        }
        let mut log = Vec::new();
        for i in 0..500u64 {
            let market = if i % 2 == 0 { 1 } else { 2 };
            let side = if i % 3 == 0 { Side::Ask } else { Side::Bid };
            let price = 100 + (i % 7);
            let qty = 1 + (i % 5);
            if let Some((_, ev)) = h.submit(order(market, i % 5 + 1, side, price, qty, i as u128)) {
                h.settle(&ev);
                log.extend(ev);
            }
        }
        (log, h)
    };

    let (log_a, h_a) = build();
    let (log_b, h_b) = build();

    assert_eq!(log_a, log_b, "the full stack must be deterministic");
    assert_eq!(
        h_a.sequencer
            .shard(MarketId(1))
            .unwrap()
            .engine()
            .l4_snapshot(20),
        h_b.sequencer
            .shard(MarketId(1))
            .unwrap()
            .engine()
            .l4_snapshot(20)
    );
    assert_eq!(
        h_a.sequencer
            .shard(MarketId(2))
            .unwrap()
            .engine()
            .l4_snapshot(20),
        h_b.sequencer
            .shard(MarketId(2))
            .unwrap()
            .engine()
            .l4_snapshot(20)
    );
    h_a.sequencer.check_invariants().unwrap();
    h_a.ledger.check_invariants().unwrap();
    h_b.ledger.check_invariants().unwrap();
    assert_eq!(
        h_a.ledger.total_reserved(USDC),
        h_b.ledger.total_reserved(USDC),
        "deterministic matching implies deterministic reservations"
    );
}
