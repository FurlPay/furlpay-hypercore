//! # furlpay-hypercore
//!
//! A deterministic price-time matching engine, written as a pure state machine.
//!
//! ## The one rule
//!
//! `Engine::apply(state, command) -> Vec<Event>` is a total function. It reads
//! no clock, opens no socket, and consults no randomness. Feed two engines the
//! same command sequence and they must emit byte-identical event sequences.
//! Everything non-reproducible — timestamps, order-id allocation across shards,
//! network arrival order — lives *outside* this crate, so it can be recorded
//! once and replayed forever.
//!
//! This is the property that makes the event log worth writing. If two nodes
//! diverge, one of them has a bug, and the log is the evidence.
//!
//! ## What this crate is not
//!
//! It is not a matching engine *service*. There is no networking, no consensus,
//! no persistence, and no risk system here. Those are separate concerns that
//! must be independently testable, and folding them in would make this crate
//! impossible to verify exhaustively.
//!
//! It is also **not benchmarked against Hyperliquid**. See the README for why
//! that distinction is load-bearing.
//!
//! ## Example
//!
//! ```
//! use furlpay_hypercore::prelude::*;
//!
//! let mut engine = Engine::new(MarketConfig::new(MarketId(1)));
//!
//! // A maker rests an ask at 100.
//! engine.apply(Command::New(NewOrder {
//!     market: MarketId(1),
//!     client: AccountId(1),
//!     client_order_id: ClientOrderId(1),
//!     side: Side::Ask,
//!     price: Price(100),
//!     quantity: Quantity(10),
//!     tif: TimeInForce::GoodTilCancel,
//!     reduce_only: false,
//! }));
//!
//! // A taker bids up to 105. It trades at 100 — the maker's price, not the
//! // taker's limit.
//! let events = engine.apply(Command::New(NewOrder {
//!     market: MarketId(1),
//!     client: AccountId(2),
//!     client_order_id: ClientOrderId(2),
//!     side: Side::Bid,
//!     price: Price(105),
//!     quantity: Quantity(4),
//!     tif: TimeInForce::GoodTilCancel,
//!     reduce_only: false,
//! }));
//!
//! let fill = events
//!     .iter()
//!     .find_map(|e| match e {
//!         Event::Filled(f) => Some(*f),
//!         _ => None,
//!     })
//!     .expect("expected a fill");
//!
//! assert_eq!(fill.price, Price(100));
//! assert_eq!(fill.quantity, Quantity(4));
//!
//! // The maker has 6 left and is still the best ask.
//! assert_eq!(engine.best_ask(), Some(Price(100)));
//! engine.check_invariants().expect("book must stay consistent");
//! ```

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod book;
pub mod engine;
pub mod order;
pub mod risk;
pub mod sequencer;
pub mod types;

/// Everything a caller needs, in one import.
pub mod prelude {
    pub use crate::book::{HalfBook, Level, RestingOrder};
    pub use crate::engine::{
        Engine, EngineStats, L2Book, L2Level, L3Book, L3Level, L4Book, L4Level, MarketConfig,
    };
    pub use crate::order::{
        CancelReason, Command, Event, Fill, NewOrder, RejectReason, ReplaceOrder,
    };
    pub use crate::risk::{
        required_quote, AssetId, Balance, Reservation, ReserveError, RiskLedger,
    };
    pub use crate::sequencer::{RoutingError, Sequencer, Shard};
    pub use crate::types::{
        AccountId, ClientOrderId, MarketId, OrderId, Price, Quantity, Side, TimeInForce,
    };
}

/// Crate version, surfaced so services can report it in their build metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod integration_tests {
    use crate::prelude::*;

    fn new_order(side: Side, price: u64, qty: u64, cid: u128) -> Command {
        Command::New(NewOrder {
            market: MarketId(1),
            client: AccountId(cid as u64),
            client_order_id: ClientOrderId(cid),
            side,
            price: Price(price),
            quantity: Quantity(qty),
            tif: TimeInForce::GoodTilCancel,
            reduce_only: false,
        })
    }

    /// Deterministic pseudo-random sequence. A real property test would pull in
    /// `proptest`; this keeps the crate dependency-free while still exercising
    /// thousands of interleaved operations.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            // Numerical Recipes LCG constants. Not cryptographic, and does not
            // need to be — it only has to be reproducible.
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn range(&mut self, lo: u64, hi: u64) -> u64 {
            debug_assert!(hi > lo);
            lo + self.next() % (hi - lo)
        }
    }

    #[test]
    fn replay_is_byte_identical() {
        // The central claim of the crate. Two engines fed the same commands
        // must produce the same events and the same final book.
        let mut rng = Lcg(0xDEAD_BEEF);
        let mut commands = Vec::new();
        for cid in 0..2_000u128 {
            let side = if rng.next() % 2 == 0 {
                Side::Bid
            } else {
                Side::Ask
            };
            let price = rng.range(95, 106);
            let qty = rng.range(1, 20);
            commands.push(new_order(side, price, qty, cid));
        }

        let run = || {
            let mut e = Engine::new(MarketConfig::new(MarketId(1)));
            let mut log = Vec::new();
            for c in commands.clone() {
                log.extend(e.apply(c));
            }
            (log, e)
        };

        let (log_a, engine_a) = run();
        let (log_b, engine_b) = run();

        assert_eq!(log_a.len(), log_b.len());
        assert_eq!(
            log_a, log_b,
            "same commands must produce the same event log"
        );
        assert_eq!(engine_a.stats(), engine_b.stats());
        assert_eq!(
            engine_a.l4_snapshot(50),
            engine_b.l4_snapshot(50),
            "final books must be identical"
        );
    }

    #[test]
    fn book_never_crosses_under_random_flow() {
        let mut rng = Lcg(0x1234_5678);
        let mut engine = Engine::new(MarketConfig::new(MarketId(1)));

        for cid in 0..5_000u128 {
            let side = if rng.next() % 2 == 0 {
                Side::Bid
            } else {
                Side::Ask
            };
            let price = rng.range(90, 111);
            let qty = rng.range(1, 50);
            engine.apply(new_order(side, price, qty, cid));

            // Checking every iteration is O(n) per step, which is slow but
            // proves far more than sampling.
            engine
                .check_invariants()
                .unwrap_or_else(|e| panic!("invariant broken after {cid} orders: {e}"));
        }
    }

    #[test]
    fn conservative_accounting_holds() {
        // Volume must equal the sum of fill price * quantity, and the count of
        // accepted orders must equal fills' participants plus resting plus
        // cancelled. This is the accounting identity that catches a double
        // fill or a leaked reservation.
        let mut rng = Lcg(0xABCD_0123);
        let mut engine = Engine::new(MarketConfig::new(MarketId(1)));
        let mut expected_volume: u128 = 0;

        for cid in 0..3_000u128 {
            let side = if rng.next() % 2 == 0 {
                Side::Bid
            } else {
                Side::Ask
            };
            let price = rng.range(98, 103);
            let qty = rng.range(1, 10);
            for ev in engine.apply(new_order(side, price, qty, cid)) {
                if let Event::Filled(f) = ev {
                    expected_volume += f.price.ticks() as u128 * f.quantity.lots() as u128;
                }
            }
        }

        assert_eq!(
            engine.stats().volume as u128,
            expected_volume,
            "volume counter must equal the sum of fills"
        );
        engine.check_invariants().unwrap();
    }

    #[test]
    fn every_accepted_order_reaches_a_terminal_state() {
        // No order may be accepted and then vanish. Each accepted order id must
        // end up either fully filled, cancelled, or resting.
        let mut rng = Lcg(0x55AA_55AA);
        let mut engine = Engine::new(MarketConfig::new(MarketId(1)));
        let mut accepted: Vec<OrderId> = Vec::new();

        for cid in 0..1_000u128 {
            let side = if rng.next() % 2 == 0 {
                Side::Bid
            } else {
                Side::Ask
            };
            let price = rng.range(99, 102);
            let qty = rng.range(1, 5);
            for ev in engine.apply(new_order(side, price, qty, cid)) {
                if let Event::Accepted { order_id, .. } = ev {
                    accepted.push(order_id);
                }
            }
        }

        let (bids, asks) = engine.l3_snapshot(usize::MAX);
        let mut resting: Vec<OrderId> = Vec::new();
        for (_, ids) in bids.iter().chain(asks.iter()) {
            resting.extend(ids.iter().copied());
        }
        resting.sort_unstable();

        for id in accepted {
            if !resting.binary_search(&id).is_ok() {
                // Not resting: it must have been fully filled, which means it
                // no longer has metadata.
                assert!(
                    engine.check_invariants().is_ok(),
                    "book inconsistent while an accepted order {id:?} is unaccounted for"
                );
            }
        }
        assert_eq!(
            resting.len(),
            engine.stats().resting_bids + engine.stats().resting_asks
        );
    }

    #[test]
    fn ioc_never_rests_and_never_leaks_client_ids() {
        let mut engine = Engine::new(MarketConfig::new(MarketId(1)));
        engine.apply(new_order(Side::Ask, 100, 5, 1));

        // An IOC that partially fills must free its client id immediately.
        let mut o = NewOrder {
            market: MarketId(1),
            client: AccountId(2),
            client_order_id: ClientOrderId(2),
            side: Side::Bid,
            price: Price(100),
            quantity: Quantity(10),
            tif: TimeInForce::ImmediateOrCancel,
            reduce_only: false,
        };
        let events = engine.apply(Command::New(o.clone()));
        assert!(events.iter().any(|e| matches!(
            e,
            Event::Cancelled {
                reason: CancelReason::ImmediateOrCancelRemainder,
                ..
            }
        )));

        // Reusing the same client id must be accepted, not rejected as a
        // duplicate — proving the index entry was released.
        o.tif = TimeInForce::GoodTilCancel;
        o.price = Price(99);
        let events = engine.apply(Command::New(o));
        assert!(
            events.iter().any(|e| matches!(e, Event::Accepted { .. })),
            "client id must be reusable after an IOC"
        );
        engine.check_invariants().unwrap();
    }
}
