//! Commands into the engine, and events out of it.
//!
//! The engine is a pure state machine: `apply(command) -> Vec<Event>`. It owns
//! no clock, no socket, no database handle, and no random number generator.
//! Everything that makes a run non-reproducible lives outside this crate.
//!
//! That constraint is what makes the event log useful. Given the same
//! sequence of commands, every node must produce the same sequence of events
//! byte for byte. If two nodes disagree, one of them has a bug — and the log
//! is the evidence.

use crate::types::{
    AccountId, ClientOrderId, MarketId, OrderId, Price, Quantity, Side, TimeInForce,
};

/// An instruction to the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Place a new order.
    New(NewOrder),
    /// Cancel a resting order by exchange-assigned id.
    Cancel { market: MarketId, order_id: OrderId },
    /// Cancel a resting order by client id. Used when the client never learned
    /// the exchange-assigned id — for example after a network timeout.
    CancelByClientId {
        market: MarketId,
        client: AccountId,
        client_order_id: ClientOrderId,
    },
    /// Atomically cancel and re-place, preserving queue priority where the
    /// price is unchanged.
    Replace(ReplaceOrder),
}

/// A new order request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewOrder {
    pub market: MarketId,
    pub client: AccountId,
    pub client_order_id: ClientOrderId,
    pub side: Side,
    pub price: Price,
    pub quantity: Quantity,
    pub tif: TimeInForce,
    pub reduce_only: bool,
}

/// A cancel/replace request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplaceOrder {
    pub market: MarketId,
    pub order_id: OrderId,
    pub price: Price,
    pub quantity: Quantity,
}

/// Why an order was rejected.
///
/// Rejections are values rather than errors so that the engine can emit them
/// as events and keep going. A malformed order must never abort the shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    /// Quantity was zero.
    ZeroQuantity,
    /// The book for this market is not open.
    MarketClosed,
    /// `AddLiquidityOnly` order would have crossed and taken liquidity.
    WouldTakeLiquidity,
    /// `reduce_only` order would have increased exposure.
    WouldIncreaseExposure,
    /// Price was zero, which is never a valid limit price.
    ZeroPrice,
    /// Duplicate `(client, client_order_id)`.
    DuplicateClientOrderId,
    /// The referenced order does not exist.
    UnknownOrder,
    /// The referenced order belongs to a different account.
    NotOrderOwner,
    /// Insufficient free balance for the reservation.
    InsufficientBalance,
    /// The order exceeded a configured per-order size limit.
    ExceedsMaxOrderSize,
}

impl RejectReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            RejectReason::ZeroQuantity => "zero_quantity",
            RejectReason::MarketClosed => "market_closed",
            RejectReason::WouldTakeLiquidity => "would_take_liquidity",
            RejectReason::WouldIncreaseExposure => "would_increase_exposure",
            RejectReason::ZeroPrice => "zero_price",
            RejectReason::DuplicateClientOrderId => "duplicate_client_order_id",
            RejectReason::UnknownOrder => "unknown_order",
            RejectReason::NotOrderOwner => "not_order_owner",
            RejectReason::InsufficientBalance => "insufficient_balance",
            RejectReason::ExceedsMaxOrderSize => "exceeds_max_order_size",
        }
    }
}

/// Why a resting order left the book without being filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelReason {
    /// Explicitly cancelled by the owner.
    UserCancelled,
    /// Cancelled and re-placed by `Command::Replace`.
    Replaced,
    /// `ImmediateOrCancel` remainder.
    ImmediateOrCancelRemainder,
    /// `AddLiquidityOnly` order that did not cross; it was rejected rather
    /// than rested only if it would have crossed. This variant is emitted
    /// when a post-only order is cancelled by the maker-protection rule.
    PostOnlyWouldCross,
    /// A resting `reduce_only` order whose position had already been closed,
    /// so filling it would have opened new exposure instead of closing it.
    ReduceOnlyViolation,
}

impl CancelReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            CancelReason::UserCancelled => "user_cancelled",
            CancelReason::Replaced => "replaced",
            CancelReason::ImmediateOrCancelRemainder => "ioc_remainder",
            CancelReason::PostOnlyWouldCross => "post_only_would_cross",
            CancelReason::ReduceOnlyViolation => "reduce_only_violation",
        }
    }
}

/// A single execution against a resting maker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fill {
    pub maker_order_id: OrderId,
    pub maker_account: AccountId,
    pub taker_order_id: OrderId,
    pub taker_account: AccountId,
    /// Always the maker's resting price, never the taker's limit. The maker
    /// set the price first and gets it; the taker gets the improvement.
    pub price: Price,
    pub quantity: Quantity,
    /// Side of the *aggressor*, so consumers do not have to infer it.
    pub taker_side: Side,
}

/// Everything the engine did, in order.
///
/// This is the output that gets written to the log and replayed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The order was accepted and assigned an id. Emitted before any fills.
    Accepted {
        order_id: OrderId,
        client: AccountId,
        client_order_id: ClientOrderId,
        side: Side,
        price: Price,
        quantity: Quantity,
    },
    /// The order was refused. No state changed.
    Rejected {
        client: AccountId,
        client_order_id: ClientOrderId,
        reason: RejectReason,
    },
    /// A trade occurred.
    Filled(Fill),
    /// The order came to rest in the book.
    Rested {
        order_id: OrderId,
        side: Side,
        price: Price,
        remaining: Quantity,
    },
    /// The order left the book without being fully filled.
    Cancelled {
        order_id: OrderId,
        remaining: Quantity,
        reason: CancelReason,
    },
    /// The order is complete: fully filled.
    Completed { order_id: OrderId },
}

impl Event {
    /// Whether this event changes book state. Useful for assertions and for
    /// deciding which events need to be persisted.
    pub const fn mutates_book(&self) -> bool {
        matches!(
            self,
            Event::Filled(_)
                | Event::Rested { .. }
                | Event::Cancelled { .. }
                | Event::Completed { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_reasons_have_distinct_wire_names() {
        let all = [
            RejectReason::ZeroQuantity,
            RejectReason::MarketClosed,
            RejectReason::WouldTakeLiquidity,
            RejectReason::WouldIncreaseExposure,
            RejectReason::ZeroPrice,
            RejectReason::DuplicateClientOrderId,
            RejectReason::UnknownOrder,
            RejectReason::NotOrderOwner,
            RejectReason::InsufficientBalance,
            RejectReason::ExceedsMaxOrderSize,
        ];
        let mut names: Vec<&str> = all.iter().map(|r| r.as_str()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(
            before,
            names.len(),
            "duplicate wire names would be ambiguous in logs"
        );
    }

    #[test]
    fn cancel_reasons_have_distinct_wire_names() {
        let all = [
            CancelReason::UserCancelled,
            CancelReason::Replaced,
            CancelReason::ImmediateOrCancelRemainder,
            CancelReason::PostOnlyWouldCross,
            CancelReason::ReduceOnlyViolation,
        ];
        let mut names: Vec<&str> = all.iter().map(|r| r.as_str()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len());
    }

    #[test]
    fn rejections_do_not_mutate_the_book() {
        let e = Event::Rejected {
            client: AccountId(1),
            client_order_id: ClientOrderId(1),
            reason: RejectReason::ZeroQuantity,
        };
        assert!(!e.mutates_book());
    }
}
