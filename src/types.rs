//! Core value types for the matching engine.
//!
//! Every price and quantity in this crate is an integer tick. There is no
//! `f64` in the hot path, and that is a deliberate design constraint rather
//! than an optimisation.
//!
//! Why: floating point addition is not associative. Two order books that
//! accumulate the same fills in a different order can disagree on total size,
//! and a book that disagrees with the exchange's book by one ULP is a book
//! that will eventually rest an order at a price nobody else can see. Integer
//! arithmetic is exact, so replay from an event log is bit-for-bit identical
//! on every machine.
//!
//! The types below are newtypes rather than bare `u64` for a second reason:
//! `Price` and `Quantity` are both integers, so a bare `u64` lets you pass a
//! price where a quantity is expected and the compiler will say nothing. That
//! bug is silent and expensive.

use std::fmt;

/// A price, in integer ticks of the instrument's tick size.
///
/// A `Price` of `1` means one tick, not one unit of quote currency. The
/// instrument definition owns the conversion to a human-readable price.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Price(pub u64);

/// A quantity, in integer lots of the instrument's lot size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Quantity(pub u64);

impl Price {
    pub const ZERO: Price = Price(0);

    #[inline]
    pub const fn new(ticks: u64) -> Self {
        Price(ticks)
    }

    #[inline]
    pub const fn ticks(self) -> u64 {
        self.0
    }
}

impl Quantity {
    pub const ZERO: Quantity = Quantity(0);

    #[inline]
    pub const fn new(lots: u64) -> Self {
        Quantity(lots)
    }

    #[inline]
    pub const fn lots(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Saturating subtraction. Used when filling a resting order: a fill can
    /// never exceed the resting size, so saturation here only ever absorbs a
    /// caller error rather than hiding a real overflow.
    #[inline]
    pub const fn saturating_sub(self, other: Quantity) -> Quantity {
        Quantity(self.0.saturating_sub(other.0))
    }
}

impl fmt::Display for Price {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Order side.
///
/// The ordering is load-bearing: `Bid < Ask` lets the sequencer index a
/// two-element array by side without a match statement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    Bid = 0,
    Ask = 1,
}

impl Side {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The side a taker on this side trades against.
    #[inline]
    pub const fn opposite(self) -> Side {
        match self {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Side::Bid => "B",
            Side::Ask => "A",
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Time in force.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeInForce {
    /// Rest in the book until filled or cancelled.
    GoodTilCancel,
    /// Fill what is available immediately, cancel the remainder.
    ImmediateOrCancel,
    /// Post only. Reject rather than take liquidity.
    ///
    /// This is the taker-fee-avoidance primitive: an `AddLiquidityOnly` order
    /// that would cross is rejected outright, never silently converted into a
    /// taker order.
    AddLiquidityOnly,
}

/// Unique order identifier, assigned by the sequencer.
///
/// Monotonic within a market shard, which makes it usable as a tiebreaker and
/// as a replay cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OrderId(pub u64);

/// Client-supplied order identifier, for idempotent submission.
///
/// A client that times out and retries must not end up with two resting
/// orders. The engine de-duplicates on `(client, client_order_id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ClientOrderId(pub u128);

/// Market identifier.
///
/// Markets are the sharding unit: each market has exactly one sequencer and
/// one matching engine, and two markets never share mutable state. That is
/// what makes it safe to match different markets on different threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MarketId(pub u32);

impl fmt::Display for MarketId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Account identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AccountId(pub u64);

impl fmt::Display for AccountId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_indexes_are_stable() {
        // The sequencer indexes arrays by `Side::index()`. If this ever
        // changes, stored replay data becomes unreadable.
        assert_eq!(Side::Bid.index(), 0);
        assert_eq!(Side::Ask.index(), 1);
    }

    #[test]
    fn sides_are_ordered() {
        assert!(Side::Bid < Side::Ask);
    }

    #[test]
    fn opposite_is_an_involution() {
        for side in [Side::Bid, Side::Ask] {
            assert_eq!(side.opposite().opposite(), side);
        }
    }

    #[test]
    fn quantity_subtraction_saturates_at_zero() {
        assert_eq!(
            Quantity::new(10).saturating_sub(Quantity::new(4)),
            Quantity::new(6)
        );
        assert_eq!(
            Quantity::new(4).saturating_sub(Quantity::new(10)),
            Quantity::ZERO
        );
    }

    #[test]
    fn price_ordering_is_numeric_not_lexicographic() {
        // Guards against anyone "helpfully" switching to string prices.
        assert!(Price::new(9) < Price::new(10));
    }
}
