//! Pre-trade risk: reserve before matching, settle after.
//!
//! # Why a reservation layer at all
//!
//! A matching engine that only checks balances *after* a fill is a matching
//! engine that lets an account with no money rest orders it cannot honour.
//! Those orders then fill against real counterparties, and the loss lands on
//! the insurance fund. So the check has to happen before the order enters the
//! book, which means the funds have to be set aside at that moment.
//!
//! That is what a reservation is: a hold. `available = balance - reserved`.
//!
//! # Where this sits relative to the engine
//!
//! ```text
//!   command ──▶ RiskGate ──▶ Engine ──▶ fills ──▶ settle
//!                 │                                │
//!                 └── reject if insufficient ──────┘
//! ```
//!
//! The gate runs *before* the engine, so a rejected order never reaches the
//! book and never produces a fill. Settlement runs *after*, releasing the
//! maker's hold and transferring value. The engine stays a pure state machine;
//! all mutable money state lives here.
//!
//! # What this is not
//!
//! This is a simple per-account, per-asset reservation ledger. It is **not** a
//! margin system: there is no cross-asset netting, no portfolio margin, no
//! liquidation price, no funding. Those belong in a risk engine that consumes
//! the fill stream this module produces. Building them here would make the
//! reservation logic untestable in isolation.
//!
//! # Overflow discipline
//!
//! Every balance operation uses checked arithmetic and returns `None`/`false`
//! on overflow rather than wrapping. A balance that silently wraps to a huge
//! number is a balance that lets someone withdraw the exchange.

use crate::types::{AccountId, OrderId, Price, Quantity};
use std::collections::HashMap;

/// An asset identifier. Deliberately opaque: the ledger does not care whether
/// it is USDC, HYPE, or a spot token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetId(pub u32);

/// One account's position in one asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Balance {
    /// Total credited funds.
    pub total: u128,
    /// Held against resting orders. Never spendable.
    pub reserved: u128,
}

impl Balance {
    #[inline]
    pub fn available(&self) -> u128 {
        self.total.saturating_sub(self.reserved)
    }
}

/// The amount held against one resting order.
///
/// Stored per order rather than recomputed, because a partial fill changes the
/// outstanding size and recomputation from a stale size would release the wrong
/// amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reservation {
    pub account: AccountId,
    pub asset: AssetId,
    pub amount: u128,
}

/// Result of trying to place a hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReserveError {
    /// Not enough unreserved balance.
    Insufficient { available: u128, required: u128 },
    /// Arithmetic would overflow `u128`. Treated as a rejection, never as a
    /// wrap: silently wrapping here would mint money.
    Overflow,
    /// A hold already exists for this order. Reserving twice would double-count
    /// the liability.
    AlreadyReserved,
}

/// Per-asset reservation ledger.
#[derive(Debug, Default)]
pub struct RiskLedger {
    balances: HashMap<(AccountId, AssetId), Balance>,
    /// Holds outstanding, keyed by the order that owns them.
    holds: HashMap<OrderId, Reservation>,
}

impl RiskLedger {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn balance(&self, account: AccountId, asset: AssetId) -> Balance {
        self.balances
            .get(&(account, asset))
            .copied()
            .unwrap_or_default()
    }

    #[inline]
    pub fn available(&self, account: AccountId, asset: AssetId) -> u128 {
        self.balance(account, asset).available()
    }

    /// Credit an account. Returns `false` on overflow.
    pub fn deposit(&mut self, account: AccountId, asset: AssetId, amount: u128) -> bool {
        let entry = self.balances.entry((account, asset)).or_default();
        match entry.total.checked_add(amount) {
            Some(v) => {
                entry.total = v;
                true
            }
            None => false,
        }
    }

    /// Debit unreserved funds. Fails if the amount exceeds what is available,
    /// so a withdrawal can never consume a hold.
    pub fn withdraw(&mut self, account: AccountId, asset: AssetId, amount: u128) -> bool {
        let entry = self.balances.entry((account, asset)).or_default();
        if amount > entry.available() {
            return false;
        }
        entry.total -= amount;
        true
    }

    /// Place a hold for an order.
    pub fn reserve(
        &mut self,
        order_id: OrderId,
        account: AccountId,
        asset: AssetId,
        amount: u128,
    ) -> Result<(), ReserveError> {
        if self.holds.contains_key(&order_id) {
            return Err(ReserveError::AlreadyReserved);
        }

        let entry = self.balances.entry((account, asset)).or_default();
        let available = entry.available();
        if amount > available {
            return Err(ReserveError::Insufficient {
                available,
                required: amount,
            });
        }
        match entry.reserved.checked_add(amount) {
            Some(v) => entry.reserved = v,
            None => return Err(ReserveError::Overflow),
        }

        self.holds.insert(
            order_id,
            Reservation {
                account,
                asset,
                amount,
            },
        );
        Ok(())
    }

    /// Reduce a hold after a partial fill or a size reduction.
    ///
    /// Returns the amount actually released. Releasing more than is held is a
    /// bug in the caller, and is clamped rather than allowed to push `reserved`
    /// below zero (which would show up later as a phantom balance).
    pub fn release(&mut self, order_id: OrderId, amount: u128) -> u128 {
        let Some(hold) = self.holds.get_mut(&order_id) else {
            return 0;
        };
        let released = amount.min(hold.amount);
        hold.amount -= released;

        if let Some(entry) = self.balances.get_mut(&(hold.account, hold.asset)) {
            entry.reserved = entry.reserved.saturating_sub(released);
        }

        if hold.amount == 0 {
            self.holds.remove(&order_id);
        }
        released
    }

    /// Release a hold entirely, e.g. on cancel or full fill.
    pub fn release_all(&mut self, order_id: OrderId) -> u128 {
        let Some(hold) = self.holds.remove(&order_id) else {
            return 0;
        };
        if let Some(entry) = self.balances.get_mut(&(hold.account, hold.asset)) {
            entry.reserved = entry.reserved.saturating_sub(hold.amount);
        }
        hold.amount
    }

    /// The hold outstanding for an order, if any.
    #[inline]
    pub fn hold(&self, order_id: OrderId) -> Option<Reservation> {
        self.holds.get(&order_id).copied()
    }

    /// Total held across all accounts for an asset.
    pub fn total_reserved(&self, asset: AssetId) -> u128 {
        self.holds
            .values()
            .filter(|h| h.asset == asset)
            .fold(0u128, |acc, h| acc.saturating_add(h.amount))
    }

    /// Number of open holds.
    #[inline]
    pub fn open_holds(&self) -> usize {
        self.holds.len()
    }

    /// Verify that per-account `reserved` equals the sum of that account's
    /// open holds. A mismatch means a hold leaked or was double-released.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut expected: HashMap<(AccountId, AssetId), u128> = HashMap::new();
        for h in self.holds.values() {
            let e = expected.entry((h.account, h.asset)).or_insert(0);
            *e = e.saturating_add(h.amount);
        }
        for (key, entry) in &self.balances {
            let want = expected.get(key).copied().unwrap_or(0);
            if entry.reserved != want {
                return Err(format!(
                    "account {:?} asset {:?}: reserved is {} but open holds total {}",
                    key.0, key.1, entry.reserved, want
                ));
            }
            if entry.reserved > entry.total {
                return Err(format!(
                    "account {:?} asset {:?}: reserved {} exceeds total {}",
                    key.0, key.1, entry.reserved, entry.total
                ));
            }
        }
        Ok(())
    }
}

/// What an order needs held, given its side, price and quantity.
///
/// Both sides hold quote currency. This is intentional and conservative: a bid
/// obviously needs quote to pay with, and an ask needs quote to cover the
/// shortfall if the instrument is not actually held. A production system for
/// spot would hold the base asset for an ask instead; that distinction belongs
/// in the instrument definition, not here.
#[inline]
pub fn required_quote(price: Price, quantity: Quantity) -> Option<u128> {
    (price.ticks() as u128).checked_mul(quantity.lots() as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    const USDC: AssetId = AssetId(0);

    #[test]
    fn deposit_then_available_equals_total() {
        let mut l = RiskLedger::new();
        assert!(l.deposit(AccountId(1), USDC, 1_000));
        assert_eq!(l.available(AccountId(1), USDC), 1_000);
    }

    #[test]
    fn reserve_reduces_available_but_not_total() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        l.reserve(OrderId(1), AccountId(1), USDC, 400).unwrap();

        let b = l.balance(AccountId(1), USDC);
        assert_eq!(b.total, 1_000);
        assert_eq!(b.reserved, 400);
        assert_eq!(b.available(), 600);
        l.check_invariants().unwrap();
    }

    #[test]
    fn reserve_beyond_available_is_rejected() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 100);
        let err = l.reserve(OrderId(1), AccountId(1), USDC, 101).unwrap_err();
        assert_eq!(
            err,
            ReserveError::Insufficient {
                available: 100,
                required: 101
            }
        );
        assert_eq!(
            l.available(AccountId(1), USDC),
            100,
            "a failed reserve must not move funds"
        );
    }

    #[test]
    fn double_reserve_for_one_order_is_rejected() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        l.reserve(OrderId(1), AccountId(1), USDC, 100).unwrap();
        assert_eq!(
            l.reserve(OrderId(1), AccountId(1), USDC, 100).unwrap_err(),
            ReserveError::AlreadyReserved
        );
        assert_eq!(
            l.balance(AccountId(1), USDC).reserved,
            100,
            "must not double-count"
        );
    }

    #[test]
    fn release_restores_available() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        l.reserve(OrderId(1), AccountId(1), USDC, 400).unwrap();
        assert_eq!(l.release(OrderId(1), 150), 150);
        assert_eq!(l.balance(AccountId(1), USDC).reserved, 250);
        assert_eq!(l.release_all(OrderId(1)), 250);
        assert_eq!(l.available(AccountId(1), USDC), 1_000);
        assert_eq!(l.open_holds(), 0);
        l.check_invariants().unwrap();
    }

    #[test]
    fn over_release_is_clamped_not_wrapped() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        l.reserve(OrderId(1), AccountId(1), USDC, 100).unwrap();
        // Releasing more than held must not push reserved negative.
        assert_eq!(l.release(OrderId(1), 500), 100);
        assert_eq!(l.balance(AccountId(1), USDC).reserved, 0);
        l.check_invariants().unwrap();
    }

    #[test]
    fn releasing_unknown_order_is_a_no_op() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        assert_eq!(l.release_all(OrderId(42)), 0);
        assert_eq!(l.available(AccountId(1), USDC), 1_000);
    }

    #[test]
    fn withdraw_cannot_touch_reserved_funds() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        l.reserve(OrderId(1), AccountId(1), USDC, 800).unwrap();

        assert!(
            !l.withdraw(AccountId(1), USDC, 300),
            "300 exceeds the 200 available"
        );
        assert!(l.withdraw(AccountId(1), USDC, 200));
        assert_eq!(l.balance(AccountId(1), USDC).reserved, 800);
        assert_eq!(l.balance(AccountId(1), USDC).total, 800);
        l.check_invariants().unwrap();
    }

    #[test]
    fn deposit_overflow_is_refused() {
        let mut l = RiskLedger::new();
        assert!(l.deposit(AccountId(1), USDC, u128::MAX));
        assert!(
            !l.deposit(AccountId(1), USDC, 1),
            "overflow must be refused, not wrapped"
        );
        assert_eq!(l.balance(AccountId(1), USDC).total, u128::MAX);
    }

    #[test]
    fn accounts_and_assets_are_isolated() {
        let mut l = RiskLedger::new();
        let hype = AssetId(1);
        l.deposit(AccountId(1), USDC, 500);
        l.deposit(AccountId(2), USDC, 500);
        l.deposit(AccountId(1), hype, 50);

        l.reserve(OrderId(1), AccountId(1), USDC, 500).unwrap();
        assert_eq!(l.available(AccountId(1), USDC), 0);
        assert_eq!(
            l.available(AccountId(2), USDC),
            500,
            "another account is untouched"
        );
        assert_eq!(
            l.available(AccountId(1), hype),
            50,
            "another asset is untouched"
        );
    }

    #[test]
    fn required_quote_is_price_times_quantity() {
        assert_eq!(required_quote(Price(100), Quantity(10)), Some(1_000));
        assert_eq!(required_quote(Price(0), Quantity(10)), Some(0));
        assert_eq!(
            required_quote(Price(u64::MAX), Quantity(u64::MAX)),
            Some((u64::MAX as u128) * (u64::MAX as u128)),
            "u128 is wide enough that the product of two u64 never overflows"
        );
    }

    #[test]
    fn invariant_catches_a_leaked_hold() {
        let mut l = RiskLedger::new();
        l.deposit(AccountId(1), USDC, 1_000);
        l.reserve(OrderId(1), AccountId(1), USDC, 100).unwrap();
        // Corrupt the balance directly to simulate a bug elsewhere.
        l.balances.get_mut(&(AccountId(1), USDC)).unwrap().reserved = 999;
        assert!(l.check_invariants().is_err());
    }
}
