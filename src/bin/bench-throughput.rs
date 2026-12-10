//! A benchmark harness that measures what it claims to measure.
//!
//! # Why not criterion
//!
//! Criterion is excellent and this crate has zero dependencies on purpose. More
//! importantly, criterion's statistical machinery is aimed at *comparing*
//! implementations, and the number this crate needs is simpler: how many
//! commands per second does one shard sustain, and what is the per-operation
//! latency distribution.
//!
//! # What this does and does not measure
//!
//! It measures **the matching engine in isolation**: no network, no consensus,
//! no disk, no serialisation. Those are the parts of a real exchange that
//! dominate end-to-end latency, and this harness says nothing about them.
//!
//! The number it produces is therefore an *upper bound* on what a real system
//! could achieve with this engine, not a claim about a deployed exchange.
//!
//! # The honest-benchmark rules this follows
//!
//! 1. **Warm up before measuring.** The first thousand operations pay for page
//!    faults and branch-predictor training. They are excluded.
//! 2. **Report the distribution, not just the mean.** A mean of 300 ns hides a
//!    p99 of 40 µs, and the p99 is what users feel.
//! 3. **State the machine.** A throughput figure without a CPU model is a
//!    number with no meaning.
//! 4. **Separate the workloads.** Insert-only, cancel-heavy, and mixed flows
//!    have different costs, and quoting one while meaning another is how
//!    marketing numbers get made.
//! 5. **Never compare to a vendor's published figure as though it were
//!    measured the same way.** Hyperliquid's "200,000 orders per second" is a
//!    documentation claim about their full system; this measures one component
//!    of a different one. See the README.

use furlpay_hypercore::prelude::*;
use std::time::{Duration, Instant};

/// Deterministic PRNG, so a benchmark run is reproducible.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo)
    }
}

fn describe_machine() -> String {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    format!("{arch}/{os}, {cpus} logical cores, release build")
}

struct Timing {
    label: &'static str,
    ops: u64,
    elapsed: Duration,
    latencies_ns: Vec<u64>,
}

impl Timing {
    fn throughput(&self) -> f64 {
        self.ops as f64 / self.elapsed.as_secs_f64()
    }

    fn percentile(&self, p: f64) -> u64 {
        if self.latencies_ns.is_empty() {
            return 0;
        }
        let mut v = self.latencies_ns.clone();
        v.sort_unstable();
        let idx = ((v.len() as f64 - 1.0) * p / 100.0).round() as usize;
        v[idx]
    }

    fn mean(&self) -> u64 {
        if self.latencies_ns.is_empty() {
            return 0;
        }
        self.latencies_ns.iter().sum::<u64>() / self.latencies_ns.len() as u64
    }

    fn report(&self) {
        println!("\n  {}", self.label);
        println!("    operations      {:>12}", self.ops);
        println!(
            "    elapsed         {:>12.3} ms",
            self.elapsed.as_secs_f64() * 1e3
        );
        println!("    throughput      {:>12.0} ops/sec", self.throughput());
        println!("    latency mean    {:>12} ns", self.mean());
        println!("    latency p50     {:>12} ns", self.percentile(50.0));
        println!("    latency p99     {:>12} ns", self.percentile(99.0));
        println!("    latency p99.9   {:>12} ns", self.percentile(99.9));
        println!("    latency max     {:>12} ns", self.percentile(100.0));
    }
}

fn config() -> MarketConfig {
    MarketConfig {
        market: MarketId(1),
        max_order_quantity: u64::MAX,
        max_price: u64::MAX,
    }
}

/// Orders that mostly rest: this measures insert + book maintenance.
fn bench_inserts(n: u64) -> Timing {
    let mut e = Engine::new(config());
    let mut rng = Lcg(0x1111_2222);
    let mut latencies = Vec::with_capacity(n as usize);

    // Warm up.
    for i in 0..2_000u128 {
        let side = if i % 2 == 0 { Side::Bid } else { Side::Ask };
        e.apply(Command::New(NewOrder {
            market: MarketId(1),
            client: AccountId(i as u64),
            client_order_id: ClientOrderId(i),
            side,
            price: Price(1_000 + (i as u64 % 500)),
            quantity: Quantity(1),
            tif: TimeInForce::GoodTilCancel,
            reduce_only: false,
        }));
    }

    // Keep the book wide so orders mostly rest instead of crossing.
    let start = Instant::now();
    for i in 0..n as u128 {
        let side = if rng.next() % 2 == 0 {
            Side::Bid
        } else {
            Side::Ask
        };
        let price = match side {
            // Bids well below, asks well above: no crossing.
            Side::Bid => 100 + rng.range(0, 50),
            Side::Ask => 1_100 + rng.range(0, 50),
        };
        let t = Instant::now();
        e.apply(Command::New(NewOrder {
            market: MarketId(1),
            client: AccountId(i as u64),
            client_order_id: ClientOrderId(i),
            side,
            price: Price(price),
            quantity: Quantity(1 + rng.range(0, 10)),
            tif: TimeInForce::GoodTilCancel,
            reduce_only: false,
        }));
        latencies.push(t.elapsed().as_nanos() as u64);
    }
    let elapsed = start.elapsed();

    Timing {
        label: "insert-only (book maintenance)",
        ops: n,
        elapsed,
        latencies_ns: latencies,
    }
}

/// Orders that cross: this measures the match loop and fill generation.
fn bench_crossing(n: u64) -> Timing {
    let mut e = Engine::new(config());
    let mut rng = Lcg(0x3333_4444);
    let mut latencies = Vec::with_capacity(n as usize);
    let mut cid = 0u128;

    // Rest a deep ask side once, then keep lifting from it. Restocking is
    // counted in the elapsed time, as it would be in production.
    let rest = |e: &mut Engine, cid: &mut u128| {
        for p in 1_000..1_050u64 {
            for _ in 0..20 {
                e.apply(Command::New(NewOrder {
                    market: MarketId(1),
                    client: AccountId(*cid as u64),
                    client_order_id: ClientOrderId(*cid),
                    side: Side::Ask,
                    price: Price(p),
                    quantity: Quantity(1),
                    tif: TimeInForce::GoodTilCancel,
                    reduce_only: false,
                }));
                *cid += 1;
            }
        }
    };

    rest(&mut e, &mut cid);

    let start = Instant::now();
    for _ in 0..n {
        if e.best_ask().is_none() {
            rest(&mut e, &mut cid);
        }
        let t = Instant::now();
        e.apply(Command::New(NewOrder {
            market: MarketId(1),
            client: AccountId(cid as u64),
            client_order_id: ClientOrderId(cid),
            side: Side::Bid,
            // Aggressive: always crosses the best ask.
            price: Price(2_000),
            quantity: Quantity(1),
            tif: TimeInForce::ImmediateOrCancel,
            reduce_only: false,
        }));
        latencies.push(t.elapsed().as_nanos() as u64);
        cid += 1;
        let _ = rng.next();
    }
    let elapsed = start.elapsed();

    Timing {
        label: "crossing (taker lifts one lot per order)",
        ops: n,
        elapsed,
        latencies_ns: latencies,
    }
}

/// Cancels against a populated book: the dominant real-world operation.
fn bench_cancels(n: u64) -> Timing {
    let mut e = Engine::new(config());
    let mut rng = Lcg(0x5555_6666);
    let mut latencies = Vec::with_capacity(n as usize);

    // Populate: 200k resting orders spread across 200 levels.
    let mut cid = 0u128;
    let mut ids: Vec<OrderId> = Vec::new();
    for level in 0..200u64 {
        for _ in 0..1_000 {
            let ev = e.apply(Command::New(NewOrder {
                market: MarketId(1),
                client: AccountId(cid as u64),
                client_order_id: ClientOrderId(cid),
                side: Side::Bid,
                price: Price(100 + level),
                quantity: Quantity(1),
                tif: TimeInForce::GoodTilCancel,
                reduce_only: false,
            }));
            if let Some(Event::Accepted { order_id, .. }) = ev.first() {
                ids.push(*order_id);
            }
            cid += 1;
        }
    }

    let start = Instant::now();
    for _ in 0..n {
        if ids.is_empty() {
            break;
        }
        let idx = rng.range(0, ids.len() as u64) as usize;
        let id = ids.swap_remove(idx);
        let t = Instant::now();
        e.apply(Command::Cancel {
            market: MarketId(1),
            order_id: id,
        });
        latencies.push(t.elapsed().as_nanos() as u64);
    }
    let elapsed = start.elapsed();

    Timing {
        label: "cancel (random order from a 200k-order book)",
        ops: latencies.len() as u64,
        elapsed,
        latencies_ns: latencies,
    }
}

/// Multi-market throughput, which is where the sharding argument lives.
fn bench_multi_market(markets: usize, per_market: u64) -> Timing {
    let mut seq = Sequencer::new();
    for m in 0..markets {
        seq.add_market(MarketConfig::new(MarketId(m as u32)));
    }

    let start = Instant::now();
    let mut ops = 0u64;
    let mut cid = 0u128;
    for round in 0..per_market {
        for m in 0..markets {
            seq.apply(Command::New(NewOrder {
                market: MarketId(m as u32),
                client: AccountId(cid as u64),
                client_order_id: ClientOrderId(cid),
                side: if round % 2 == 0 { Side::Bid } else { Side::Ask },
                // Distinct price bands per market so nothing crosses.
                price: Price(100 + (m as u64 * 1_000) + (round % 100)),
                quantity: Quantity(1),
                tif: TimeInForce::GoodTilCancel,
                reduce_only: false,
            }))
            .unwrap();
            cid += 1;
            ops += 1;
        }
    }
    let elapsed = start.elapsed();

    Timing {
        label: "multi-market round-robin (sharded, single-threaded driver)",
        ops,
        elapsed,
        latencies_ns: Vec::new(),
    }
}

fn main() {
    println!("furlpay-hypercore benchmark");
    println!("  machine: {}", describe_machine());
    println!("  NOTE: measures the matching engine only. No network, no consensus,");
    println!("        no disk. These are component numbers, not exchange numbers.");
    println!("  NOTE: single-threaded unless stated. Sharding parallelises across");
    println!("        markets; this harness does not spawn threads, so it reports");
    println!("        one core's worth of work.");
    println!("  NOTE: run it more than once. Timer resolution on Windows is coarse");
    println!("        and single runs vary by 30-40%. Quote the range, not the best.");

    let scale: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500_000);

    println!("\n=== workloads (n = {scale}) ===");

    bench_inserts(scale).report();
    bench_crossing(scale).report();
    bench_cancels(scale.min(200_000)).report();
    bench_multi_market(64, scale / 64).report();

    println!("\n=== how to read this ===");
    println!("  The insert and cancel numbers bound what one shard can absorb.");
    println!("  The crossing number bounds what one shard can match.");
    println!("  Real throughput is min(insert, cancel) in the order mix you actually");
    println!("  see, divided by whatever your network and consensus layers cost.");
    println!("  Multiply by the number of markets you run to get a system total —");
    println!("  provided you actually run them on separate cores, which this");
    println!("  harness does not do.");
}
