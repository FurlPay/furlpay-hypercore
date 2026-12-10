//! A one-sided price-level book with FIFO priority within each level.
//!
//! The structure is deliberately the same shape HyperCore's reference
//! implementation uses, because it is the right shape:
//!
//! * `BTreeMap<Price, Level>` for O(log n) best-price access and ordered
//!   iteration when walking the book.
//! * A FIFO queue of order ids per level for time priority.
//! * `HashMap<OrderId, (Side, Price)>` for O(1) cancel lookup, so a cancel
//!   does not have to search the tree.
//!
//! Cancellation is the dominant operation on any real book, so the index that
//! makes cancels cheap is worth the memory it costs.

use crate::types::{OrderId, Price, Quantity};
use std::collections::{BTreeMap, HashMap, VecDeque};

/// A resting order's mutable state.
///
/// Only the fields that change over the order's life live here. Immutable
/// fields (account, side, original size) live in the engine's order table,
/// because duplicating them per price level wastes cache lines on the hot
/// matching path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestingOrder {
    pub id: OrderId,
    pub remaining: Quantity,
    /// Monotonic arrival sequence, used to prove FIFO ordering in tests.
    pub sequence: u64,
}

/// One price level: a FIFO queue of resting orders.
#[derive(Debug, Clone, Default)]
pub struct Level {
    orders: VecDeque<RestingOrder>,
}

impl Level {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.orders.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.orders.len()
    }

    /// Total resting size at this level. O(n) in orders per level; callers on
    /// the hot path use `front()` instead.
    pub fn total_size(&self) -> Quantity {
        let mut sum: u64 = 0;
        for o in &self.orders {
            sum = sum.saturating_add(o.remaining.lots());
        }
        Quantity(sum)
    }

    #[inline]
    pub fn front(&self) -> Option<&RestingOrder> {
        self.orders.front()
    }

    #[inline]
    pub fn front_mut(&mut self) -> Option<&mut RestingOrder> {
        self.orders.front_mut()
    }

    /// Append to the back. Time priority is arrival order, so new orders never
    /// jump the queue.
    #[inline]
    pub fn push_back(&mut self, order: RestingOrder) {
        self.orders.push_back(order);
    }

    /// Remove a specific order from the middle of the queue, preserving the
    /// relative order of the rest.
    pub fn remove(&mut self, id: OrderId) -> Option<RestingOrder> {
        let pos = self.orders.iter().position(|o| o.id == id)?;
        self.orders.remove(pos)
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &RestingOrder> {
        self.orders.iter()
    }

    /// Change an order's remaining size without moving it in the queue.
    ///
    /// This exists for the amend path. A market maker that reduces size at an
    /// unchanged price must keep its queue position — if a size reduction sent
    /// the order to the back, quoting would be a losing strategy and the book
    /// would thin out. `VecDeque` has no index-assignment helper, so the entry
    /// is reached by position and mutated in place.
    ///
    /// Returns `false` if the order is not resting at this level.
    pub fn set_size_preserving_position(&mut self, id: OrderId, quantity: Quantity) -> bool {
        let Some(pos) = self.orders.iter().position(|o| o.id == id) else {
            return false;
        };
        if let Some(order) = self.orders.get_mut(pos) {
            order.remaining = quantity;
            true
        } else {
            false
        }
    }

    /// The remaining size of a specific order at this level, if present.
    #[inline]
    pub fn remaining_of(&self, id: OrderId) -> Option<Quantity> {
        self.orders.iter().find(|o| o.id == id).map(|o| o.remaining)
    }

    /// Drop the front order when it has been fully filled.
    #[inline]
    pub fn pop_front(&mut self) -> Option<RestingOrder> {
        self.orders.pop_front()
    }
}

/// One side of the book.
///
/// `Bid` and `Ask` share this type. The only difference is which end of the
/// tree is "best", which `best()` resolves from the side.
#[derive(Debug, Clone)]
pub struct HalfBook {
    levels: BTreeMap<Price, Level>,
    index: HashMap<OrderId, Price>,
    side: crate::types::Side,
    resting_count: usize,
}

impl HalfBook {
    pub fn new(side: crate::types::Side) -> Self {
        Self {
            levels: BTreeMap::new(),
            index: HashMap::new(),
            side,
            resting_count: 0,
        }
    }

    #[inline]
    pub fn side(&self) -> crate::types::Side {
        self.side
    }

    /// The best price on this side: highest bid, lowest ask.
    ///
    /// Returns `None` for an empty book. Note that this is the only place the
    /// bid/ask asymmetry appears; everything else is symmetric.
    #[inline]
    pub fn best(&self) -> Option<Price> {
        match self.side {
            crate::types::Side::Bid => self.levels.keys().next_back().copied(),
            crate::types::Side::Ask => self.levels.keys().next().copied(),
        }
    }

    /// Iterate levels from best to worst.
    ///
    /// Bids descend, asks ascend. Implemented by collecting the keys first
    /// because `BTreeMap` cannot be iterated in reverse conditionally without
    /// two different iterator types; the collection is over price levels, not
    /// orders, so it stays small (tens of entries in practice).
    pub fn levels_best_first(&self) -> Vec<(Price, &Level)> {
        match self.side {
            crate::types::Side::Bid => self.levels.iter().rev().map(|(p, l)| (*p, l)).collect(),
            crate::types::Side::Ask => self.levels.iter().map(|(p, l)| (*p, l)).collect(),
        }
    }

    #[inline]
    pub fn level(&self, price: Price) -> Option<&Level> {
        self.levels.get(&price)
    }

    #[inline]
    pub fn level_mut(&mut self, price: Price) -> Option<&mut Level> {
        self.levels.get_mut(&price)
    }

    /// Whether an order with this id is resting here.
    #[inline]
    pub fn contains(&self, id: OrderId) -> bool {
        self.index.contains_key(&id)
    }

    #[inline]
    pub fn resting_count(&self) -> usize {
        self.resting_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Rest an order at the back of its level.
    pub fn rest(&mut self, price: Price, order: RestingOrder) {
        let id = order.id;
        self.levels.entry(price).or_default().push_back(order);
        self.index.insert(id, price);
        self.resting_count += 1;
    }

    /// Remove an order, dropping the level if it becomes empty.
    ///
    /// Returns the removed order. Removing the level eagerly matters: a book
    /// that accumulates empty levels will report a stale best price and cross
    /// against nothing.
    pub fn cancel(&mut self, id: OrderId) -> Option<RestingOrder> {
        let price = self.index.remove(&id)?;
        let level = self.levels.get_mut(&price)?;
        let removed = level.remove(id);
        if level.is_empty() {
            self.levels.remove(&price);
        }
        if removed.is_some() {
            self.resting_count -= 1;
        }
        removed
    }

    /// Reduce the front order's remaining size after a fill, removing it if
    /// exhausted.
    ///
    /// Returns `true` if the order was fully consumed.
    pub fn reduce_front(&mut self, price: Price, filled: Quantity) -> bool {
        let Some(level) = self.levels.get_mut(&price) else {
            return false;
        };
        let Some(front) = level.front_mut() else {
            return false;
        };
        front.remaining = front.remaining.saturating_sub(filled);
        if front.remaining.is_zero() {
            let id = front.id;
            level.pop_front();
            self.index.remove(&id);
            self.resting_count -= 1;
            if level.is_empty() {
                self.levels.remove(&price);
            }
            return true;
        }
        false
    }

    /// Debug-only invariant check. O(n) and not on any hot path.
    ///
    /// Verifies that the index and the levels agree — a mismatch means a
    /// cancel will silently fail later, which is far worse than failing here.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut counted = 0usize;
        for (price, level) in &self.levels {
            if level.is_empty() {
                return Err(format!("empty level left in book at {price}"));
            }
            for order in level.iter() {
                match self.index.get(&order.id) {
                    Some(p) if *p == *price => {}
                    Some(p) => {
                        return Err(format!(
                            "order {} indexed at {} but resting at {}",
                            order.id.0, p, price
                        ))
                    }
                    None => return Err(format!("order {} resting but not indexed", order.id.0)),
                }
                if order.remaining.is_zero() {
                    return Err(format!(
                        "order {} rests with zero remaining size",
                        order.id.0
                    ));
                }
                counted += 1;
            }
        }
        if counted != self.resting_count {
            return Err(format!(
                "resting_count is {} but {} orders found",
                self.resting_count, counted
            ));
        }
        if counted != self.index.len() {
            return Err(format!(
                "index has {} entries but {} orders resting",
                self.index.len(),
                counted
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Side;

    fn order(id: u64, remaining: u64, sequence: u64) -> RestingOrder {
        RestingOrder {
            id: OrderId(id),
            remaining: Quantity(remaining),
            sequence,
        }
    }

    #[test]
    fn bids_best_is_highest() {
        let mut b = HalfBook::new(Side::Bid);
        b.rest(Price(100), order(1, 5, 0));
        b.rest(Price(102), order(2, 5, 1));
        b.rest(Price(101), order(3, 5, 2));
        assert_eq!(b.best(), Some(Price(102)));
    }

    #[test]
    fn asks_best_is_lowest() {
        let mut b = HalfBook::new(Side::Ask);
        b.rest(Price(100), order(1, 5, 0));
        b.rest(Price(98), order(2, 5, 1));
        b.rest(Price(99), order(3, 5, 2));
        assert_eq!(b.best(), Some(Price(98)));
    }

    #[test]
    fn fifo_order_preserved_within_level() {
        let mut b = HalfBook::new(Side::Bid);
        b.rest(Price(100), order(1, 5, 0));
        b.rest(Price(100), order(2, 5, 1));
        b.rest(Price(100), order(3, 5, 2));
        let ids: Vec<u64> = b
            .level(Price(100))
            .unwrap()
            .iter()
            .map(|o| o.id.0)
            .collect();
        assert_eq!(ids, vec![1, 2, 3]);
    }

    #[test]
    fn removing_middle_preserves_relative_order() {
        let mut b = HalfBook::new(Side::Bid);
        for i in 1..=3 {
            b.rest(Price(100), order(i, 5, i));
        }
        b.cancel(OrderId(2)).unwrap();
        let ids: Vec<u64> = b
            .level(Price(100))
            .unwrap()
            .iter()
            .map(|o| o.id.0)
            .collect();
        assert_eq!(ids, vec![1, 3]);
    }

    #[test]
    fn cancelling_last_order_drops_the_level() {
        let mut b = HalfBook::new(Side::Bid);
        b.rest(Price(100), order(1, 5, 0));
        b.cancel(OrderId(1)).unwrap();
        assert!(
            b.level(Price(100)).is_none(),
            "stale level would report a phantom best price"
        );
        assert_eq!(b.best(), None);
        assert!(b.is_empty());
    }

    #[test]
    fn reduce_front_removes_exhausted_order() {
        let mut b = HalfBook::new(Side::Ask);
        b.rest(Price(100), order(1, 5, 0));
        b.rest(Price(100), order(2, 5, 1));
        let fully = b.reduce_front(Price(100), Quantity(5));
        assert!(fully);
        assert_eq!(b.best(), Some(Price(100)));
        assert_eq!(b.level(Price(100)).unwrap().len(), 1);
        assert!(!b.contains(OrderId(1)));
    }

    #[test]
    fn reduce_front_partial_keeps_order_in_place() {
        let mut b = HalfBook::new(Side::Ask);
        b.rest(Price(100), order(1, 5, 0));
        let fully = b.reduce_front(Price(100), Quantity(2));
        assert!(!fully);
        assert_eq!(
            b.level(Price(100)).unwrap().front().unwrap().remaining,
            Quantity(3)
        );
    }

    #[test]
    fn invariants_hold_after_mixed_operations() {
        let mut b = HalfBook::new(Side::Bid);
        for i in 1..=10u64 {
            b.rest(Price(100 + i % 3), order(i, 5, i));
        }
        for i in (1..=10u64).step_by(2) {
            b.cancel(OrderId(i));
        }
        b.check_invariants().expect("book should be consistent");
    }

    #[test]
    fn levels_iterate_best_first_for_both_sides() {
        let mut bids = HalfBook::new(Side::Bid);
        let mut asks = HalfBook::new(Side::Ask);
        for p in [100u64, 101, 102] {
            bids.rest(Price(p), order(p, 1, 0));
            asks.rest(Price(p), order(p, 1, 0));
        }
        let bid_prices: Vec<u64> = bids
            .levels_best_first()
            .iter()
            .map(|(p, _)| p.ticks())
            .collect();
        let ask_prices: Vec<u64> = asks
            .levels_best_first()
            .iter()
            .map(|(p, _)| p.ticks())
            .collect();
        assert_eq!(bid_prices, vec![102, 101, 100]);
        assert_eq!(ask_prices, vec![100, 101, 102]);
    }
}
