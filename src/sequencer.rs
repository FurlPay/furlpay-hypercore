//! Sharded sequencing: many markets, one writer per market.
//!
//! # The design in one sentence
//!
//! Match in parallel across markets, never within a market.
//!
//! # Why that is the right boundary
//!
//! Two orders in the same market can interact, so they must be ordered
//! relative to each other or the book will diverge between replicas. Two
//! orders in different markets cannot interact at all — an ETH-PERP bid has no
//! mechanical relationship to a BTC-PERP ask — so there is no reason to
//! serialise them against each other.
//!
//! Market is therefore the natural sharding unit, and the one HyperCore itself
//! uses. Making the boundary anything finer (price level, account) would
//! require cross-shard coordination on every match, which is where the whole
//! performance advantage disappears.
//!
//! # The single-writer invariant
//!
//! Each [`Shard`] is owned by exactly one thread and mutated only through
//! `&mut self`. There is no lock inside a shard, because there is no
//! contention inside a shard. Determinism follows directly: commands arrive in
//! a total order per market, and the engine is a pure function of that order.
//!
//! This module does **not** provide cross-market atomicity, and it should not.
//! A portfolio-margin check that spans markets belongs in a pre-trade risk
//! stage that runs *before* sequencing, or in the ledger afterwards. Putting it
//! inside the matching loop would require holding two shards at once, which is
//! exactly the lock ordering problem the sharding exists to avoid.

use crate::engine::{Engine, EngineStats, MarketConfig};
use crate::order::{Command, Event};
use crate::types::MarketId;
use std::collections::HashMap;

/// A single sequencer + engine pair for one market.
///
/// Owns its market exclusively. The `sequence` counter is the market's logical
/// clock: it advances once per applied command, so a replica that has applied
/// the same number of commands must be in the same state.
#[derive(Debug)]
pub struct Shard {
    engine: Engine,
    /// Number of commands applied to this shard. This is the replay cursor.
    sequence: u64,
}

impl Shard {
    pub fn new(config: MarketConfig) -> Self {
        Self {
            engine: Engine::new(config),
            sequence: 0,
        }
    }

    #[inline]
    pub fn market(&self) -> MarketId {
        self.engine.market()
    }

    /// Commands applied so far. A replica must report the same value.
    #[inline]
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    #[inline]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Apply a command and advance the logical clock.
    ///
    /// The command's `market` field is *not* re-validated here; routing already
    /// guaranteed it matches. Re-checking would be a second source of truth.
    pub fn apply(&mut self, cmd: Command) -> Vec<Event> {
        let events = self.engine.apply(cmd);
        self.sequence += 1;
        events
    }

    pub fn stats(&self) -> EngineStats {
        self.engine.stats()
    }
}

/// Why a command could not be routed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingError {
    /// No shard is configured for this market.
    UnknownMarket(MarketId),
}

impl core::fmt::Display for RoutingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RoutingError::UnknownMarket(m) => write!(f, "no shard for market {m}"),
        }
    }
}

impl std::error::Error for RoutingError {}

/// Routes commands to the shard that owns their market.
///
/// This is the single-threaded reference implementation. A production
/// deployment runs one of these per core with a queue feeding each, but the
/// routing rule and the determinism guarantee are identical — which is why the
/// reference version is worth having: it is the oracle the concurrent version
/// is tested against.
#[derive(Debug)]
pub struct Sequencer {
    shards: HashMap<MarketId, Shard>,
}

impl Sequencer {
    pub fn new() -> Self {
        Self {
            shards: HashMap::new(),
        }
    }

    /// Register a market. Returns `false` if it was already registered, so a
    /// duplicate configuration is a loud no-op rather than a silent reset.
    pub fn add_market(&mut self, config: MarketConfig) -> bool {
        if self.shards.contains_key(&config.market) {
            return false;
        }
        self.shards.insert(config.market, Shard::new(config));
        true
    }

    #[inline]
    pub fn shard(&self, market: MarketId) -> Option<&Shard> {
        self.shards.get(&market)
    }

    #[inline]
    pub fn shard_mut(&mut self, market: MarketId) -> Option<&mut Shard> {
        self.shards.get_mut(&market)
    }

    #[inline]
    pub fn market_count(&self) -> usize {
        self.shards.len()
    }

    /// The market a command targets.
    #[inline]
    fn market_of(cmd: &Command) -> MarketId {
        match cmd {
            Command::New(o) => o.market,
            Command::Cancel { market, .. } => *market,
            Command::CancelByClientId { market, .. } => *market,
            Command::Replace(r) => r.market,
        }
    }

    /// Route and apply one command.
    pub fn apply(&mut self, cmd: Command) -> Result<Vec<Event>, RoutingError> {
        let market = Self::market_of(&cmd);
        match self.shards.get_mut(&market) {
            Some(shard) => Ok(shard.apply(cmd)),
            None => Err(RoutingError::UnknownMarket(market)),
        }
    }

    /// Aggregate stats across every market.
    pub fn total_stats(&self) -> EngineStats {
        let mut total = EngineStats::default();
        for shard in self.shards.values() {
            let s = shard.stats();
            total.accepted += s.accepted;
            total.rejected += s.rejected;
            total.fills += s.fills;
            total.volume += s.volume;
            total.resting_bids += s.resting_bids;
            total.resting_asks += s.resting_asks;
        }
        total
    }

    /// Sequence numbers per market, sorted for a stable comparison.
    pub fn sequences(&self) -> Vec<(MarketId, u64)> {
        let mut v: Vec<(MarketId, u64)> = self
            .shards
            .iter()
            .map(|(m, s)| (*m, s.sequence()))
            .collect();
        v.sort_unstable_by_key(|(m, _)| *m);
        v
    }

    /// Verify every shard's book is internally consistent.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut markets: Vec<&MarketId> = self.shards.keys().collect();
        markets.sort_unstable();
        for m in markets {
            self.shards[m]
                .engine
                .check_invariants()
                .map_err(|e| format!("market {m}: {e}"))?;
        }
        Ok(())
    }
}

impl Default for Sequencer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::order::NewOrder;
    use crate::types::{AccountId, ClientOrderId, Price, Quantity, Side, TimeInForce};

    fn cfg(market: u32) -> MarketConfig {
        MarketConfig::new(MarketId(market))
    }

    fn order(market: u32, side: Side, price: u64, qty: u64, cid: u128) -> Command {
        Command::New(NewOrder {
            market: MarketId(market),
            client: AccountId(cid as u64),
            client_order_id: ClientOrderId(cid),
            side,
            price: Price(price),
            quantity: Quantity(qty),
            tif: TimeInForce::GoodTilCancel,
            reduce_only: false,
        })
    }

    #[test]
    fn commands_route_to_their_market() {
        let mut seq = Sequencer::new();
        seq.add_market(cfg(1));
        seq.add_market(cfg(2));

        seq.apply(order(1, Side::Bid, 100, 10, 1)).unwrap();
        seq.apply(order(2, Side::Bid, 200, 10, 2)).unwrap();

        assert_eq!(seq.shard(MarketId(1)).unwrap().stats().resting_bids, 1);
        assert_eq!(seq.shard(MarketId(2)).unwrap().stats().resting_bids, 1);
        assert_eq!(seq.sequences(), vec![(MarketId(1), 1), (MarketId(2), 1)]);
    }

    #[test]
    fn markets_are_fully_isolated() {
        // An order in market 1 must never see liquidity in market 2. If
        // sharding leaked, this cross-market "cross" would trade.
        let mut seq = Sequencer::new();
        seq.add_market(cfg(1));
        seq.add_market(cfg(2));

        seq.apply(order(1, Side::Ask, 100, 10, 1)).unwrap();
        let events = seq.apply(order(2, Side::Bid, 100, 10, 2)).unwrap();

        assert!(
            !events.iter().any(|e| matches!(e, Event::Filled(_))),
            "liquidity must not cross market boundaries"
        );
        assert_eq!(seq.shard(MarketId(2)).unwrap().stats().resting_bids, 1);
    }

    #[test]
    fn unknown_market_is_an_error_not_a_panic() {
        let mut seq = Sequencer::new();
        seq.add_market(cfg(1));
        let err = seq.apply(order(9, Side::Bid, 100, 1, 1)).unwrap_err();
        assert_eq!(err, RoutingError::UnknownMarket(MarketId(9)));
    }

    #[test]
    fn duplicate_market_registration_is_rejected() {
        let mut seq = Sequencer::new();
        assert!(seq.add_market(cfg(1)));
        assert!(
            !seq.add_market(cfg(1)),
            "re-adding must not reset a live shard"
        );
        seq.apply(order(1, Side::Bid, 100, 10, 1)).unwrap();
        // A reset would have dropped this order.
        assert_eq!(seq.shard(MarketId(1)).unwrap().stats().resting_bids, 1);
    }

    #[test]
    fn sequence_advances_once_per_command() {
        let mut seq = Sequencer::new();
        seq.add_market(cfg(1));
        for i in 0..10u128 {
            seq.apply(order(1, Side::Bid, 100 + (i as u64 % 3), 1, i))
                .unwrap();
        }
        assert_eq!(seq.shard(MarketId(1)).unwrap().sequence(), 10);
    }

    #[test]
    fn interleaved_markets_produce_identical_per_market_logs() {
        // The determinism claim at the sequencer level: the order in which two
        // *different* markets are interleaved must not affect either market's
        // own event stream.
        let build = |interleave: bool| {
            let mut seq = Sequencer::new();
            seq.add_market(cfg(1));
            seq.add_market(cfg(2));
            let mut log1 = Vec::new();
            let mut log2 = Vec::new();

            for i in 0..200u128 {
                let p1 = 100 + (i as u64 % 5);
                let p2 = 200 + (i as u64 % 7);
                if interleave {
                    log1.extend(seq.apply(order(1, Side::Bid, p1, 3, i)).unwrap());
                    log2.extend(seq.apply(order(2, Side::Ask, p2, 3, i + 1000)).unwrap());
                } else {
                    log2.extend(seq.apply(order(2, Side::Ask, p2, 3, i + 1000)).unwrap());
                    log1.extend(seq.apply(order(1, Side::Bid, p1, 3, i)).unwrap());
                }
            }
            (log1, log2)
        };

        let (a1, a2) = build(true);
        let (b1, b2) = build(false);
        assert_eq!(a1, b1, "market 1 log must not depend on market 2 activity");
        assert_eq!(a2, b2, "market 2 log must not depend on market 1 activity");
    }

    #[test]
    fn total_stats_are_the_sum_of_shards() {
        let mut seq = Sequencer::new();
        seq.add_market(cfg(1));
        seq.add_market(cfg(2));
        seq.apply(order(1, Side::Ask, 100, 5, 1)).unwrap();
        seq.apply(order(1, Side::Bid, 100, 5, 2)).unwrap();
        seq.apply(order(2, Side::Ask, 200, 5, 3)).unwrap();
        seq.apply(order(2, Side::Bid, 200, 5, 4)).unwrap();

        let total = seq.total_stats();
        assert_eq!(total.fills, 2);
        assert_eq!(total.volume, 500 + 1000);
        assert_eq!(total.accepted, 4);
        seq.check_invariants().unwrap();
    }
}
