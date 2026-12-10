# furlpay-hypercore

![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)
![Zero dependencies](https://img.shields.io/badge/Zero%20dependencies-4C1?style=flat-square)
![No unsafe](https://img.shields.io/badge/unsafe-forbidden-4C1?style=flat-square)
![Tests](https://img.shields.io/badge/tests-77%20passing-4C1?style=flat-square)
![MSRV](https://img.shields.io/badge/MSRV-1.75-000000?style=flat-square&logo=rust&logoColor=white)
![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)

A deterministic price-time matching engine, written as a pure state machine.

Zero dependencies. No `unsafe`. 77 tests. Measured, not asserted.

```
insert   0.81 – 0.89 M ops/sec      p50 700 ns    p99 1.5 – 2.0 µs
cross    1.14 – 1.27 M ops/sec      p50 500 ns    p99 0.7 – 1.2 µs
cancel   0.58 – 0.77 M ops/sec      p50 1.0 – 1.2 µs   p99 3.7 – 6.0 µs
```

*One core, engine only. See [Benchmarks](#benchmarks) for exactly what that excludes.*

---

## What this is

The matching core of FurlPay HyperCore: the component that turns an ordered
stream of order commands into trades and book state, reproducibly.

It is deliberately small. It is not an exchange, and it does not pretend to be
one — there is no networking, no consensus, no persistence, no margin system.
Those are separate concerns that must be independently verifiable, and folding
them in would make this crate impossible to test exhaustively.

## The one invariant everything else serves

```rust
Engine::apply(state, command) -> Vec<Event>
```

is a **total function**. No clock, no socket, no randomness. Given the same
command sequence, two engines must emit byte-identical event streams.

This is not a stylistic preference. It is what makes the event log worth
writing: if two replicas diverge, one of them has a bug, and the log is the
evidence. Every design decision below follows from it.

| Decision | Because |
|---|---|
| `u64` ticks, never `f64` | Float addition is not associative. Two books accumulating the same fills in a different order would disagree by an ULP, and a book that disagrees by an ULP eventually rests an order at a price nobody else can see. |
| `Price(u64)` / `Quantity(u64)` newtypes | Both are integers. A bare `u64` lets you pass a price where a quantity is expected and the compiler says nothing. That bug is silent and expensive. |
| `Side::Bid = 0`, `Side::Ask = 1` | The ordering is load-bearing: it lets the sequencer index a two-element array without a match. Changing it breaks stored replay data, so a test asserts it. |
| Validation before mutation | A rejected order leaves the engine byte-identical. There is no "roll back" path because there is nothing to roll back. |
| Trades at the maker's price | The maker committed capital and took the risk of resting. Reversing this makes resting systematically unprofitable and empties the book. |

## Layout

```
src/
  types.rs      Price, Quantity, Side, TimeInForce — the integer-only value types
  order.rs      Command (in) and Event (out); the wire vocabulary
  book.rs       HalfBook: BTreeMap<Price, Level> + FIFO queue + OrderId index
  engine.rs     The matching state machine, per market
  sequencer.rs  Sharded routing: one writer per market, many markets in parallel
  risk.rs       Pre-trade reservation ledger; holds, not balances
tests/
  integration.rs  The full stack wired together, end to end
src/bin/
  bench-throughput.rs
```

### Why `BTreeMap` for price levels and a `VecDeque` for orders

`BTreeMap<Price, Level>` gives O(log n) best-price access and ordered iteration
when walking the book. A `HashMap<OrderId, Price>` index makes cancels O(1)
instead of a tree search — cancels are the dominant operation on any real book,
so that index earns its memory. Within a level, FIFO is a `VecDeque` because
time priority *is* arrival order.

This is the same shape HyperCore's reference order book server uses, which is
the strongest available evidence that it is the right shape.

### Why market is the sharding unit

Two orders in the same market can interact, so they must be ordered relative to
each other. Two orders in different markets cannot interact at all — an ETH-PERP
bid has no mechanical relationship to a BTC-PERP ask — so serialising them
against each other buys nothing and costs everything.

A `Shard` is owned by exactly one thread and mutated only through `&mut self`.
No lock inside a shard, because there is no contention inside a shard.
Determinism follows: commands arrive in a total order per market, and the engine
is a pure function of that order.

A test proves the boundary holds by interleaving two markets in opposite orders
and asserting each market's own event stream is unchanged.

### Why a reservation ledger instead of balance checks

An engine that only checks balances *after* a fill lets an account with no money
rest orders it cannot honour. Those orders fill against real counterparties and
the loss lands on the insurance fund. So funds must be set aside *before* the
order enters the book — that is a hold, and `available = total - reserved`.

`RiskLedger` is a simple per-account, per-asset reservation ledger. It is **not**
a margin system: no cross-asset netting, no portfolio margin, no liquidation
price, no funding. Those belong in a risk engine that consumes the fill stream.
Every balance operation is checked and refuses to wrap — a balance that silently
wraps to a huge number is a balance that lets someone withdraw the exchange.

### Two details worth knowing about

**Amend keeps queue position.** A market maker reducing size at an unchanged
price stays in place (`Level::set_size_preserving_position`). If a size
reduction sent the order to the back of the queue, quoting would be a losing
strategy and the book would thin out. A test asserts the reduced order still
fills first.

**`reduce_only` is re-checked at fill time.** A resting reduce-only order can
still over-fill: the position it was reducing may have been closed by something
else while it rested. When that happens the order is cancelled
(`CancelReason::ReduceOnlyViolation`) rather than allowed to flip the position —
which is exactly the exposure the flag exists to prevent.

## Benchmarks

Measured on `x86_64/windows`, release build, single-threaded, three runs at
1,000,000 operations. The ranges below are the observed spread, not the best
run.

| Workload | Throughput | p50 | p99 |
|---|---|---|---|
| insert-only (book maintenance) | 0.81 – 0.89 M ops/s | 700 ns | 1.5 – 2.0 µs |
| crossing (taker lifts 1 lot) | 1.14 – 1.27 M ops/s | 500 ns | 0.7 – 1.2 µs |
| cancel (random, 200k-order book) | 0.58 – 0.77 M ops/s | 1.0 – 1.2 µs | 3.7 – 6.0 µs |

```bash
cargo run --release --bin bench-throughput -- 1000000
```

### What these numbers do not mean

They measure **the matching engine alone**. Excluded: network, consensus,
serialisation, persistence, risk checks, and the operating system's scheduler.
Those dominate end-to-end latency in any real exchange. These are *component*
numbers, and they are an **upper bound** on what a deployed system using this
engine could achieve — not a claim about a deployed exchange.

They are also single-core. Sharding parallelises across markets, but this
harness does not spawn threads, so it reports one core's worth of work.

### On "200,000 orders/sec"

Hyperliquid's documentation states HyperCore supports approximately 200,000
orders per second. That is a **vendor claim about their complete system**, not
an independently measured benchmark, and it is not comparable to the numbers
above — which measure one component of a different codebase on unknown hardware
under an unknown workload mix.

This project will not quote a marketing throughput figure. When it has a
number worth publishing, it will be a reproducible benchmark programme:
fixed hardware, published workload definitions, and a harness anyone can run.
Until then, the numbers above are what can be defended.

A related trap: the widely-cited "23,724 operations/sec" figure for Q2 2026
measures *operations*, not *orders*. Mixing the two units is how a 10×
overstatement gets into a deck without anyone lying.

## Build and test

```bash
cargo test                    # 68 unit + 8 integration + 1 doctest
cargo clippy --all-targets    # clean
cargo doc --open
```

Requires Rust 1.75+. No dependencies, so `cargo build` needs no network. The
MSRV is verified, not assumed: `cargo +1.75.0 test` passes the full suite.

CI runs the matrix on Linux, Windows, and macOS against both `stable` and
`1.75`, with `-D warnings` on clippy. **The CI jobs in this repository do not
currently run** — GitHub Actions is disabled org-wide by an account billing
lock, so every job fails in four seconds without starting a runner. That is an
account issue, not a code issue, and it affects every FurlPay repository.
Until it is resolved, the numbers and pass counts above come from local runs on
Windows; treat the Linux and macOS columns as unverified.

## Status

Early. The matching core, sharding, and reservation ledger are implemented and
tested. Not yet built:

- Double-entry settlement (fills currently move orders, not money)
- Margin, funding, and liquidation
- Persistence and event-log replay to disk
- A concurrent multi-threaded sequencer (the reference one is single-threaded,
  and is the oracle the concurrent version will be tested against)
- Wire format and RPC surface

## License

Apache-2.0. See [LICENSE](LICENSE).
