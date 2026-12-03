// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded-load, sticky DP ranks for `--dp-rank-policy conversation_hash`.
//!
//! A conversation's key (see [`super::conversation_key`]) hashes to a rank as a
//! session header would. Hashing alone ignores load, so a few busy
//! conversations can pile onto one rank. Here a new conversation takes its
//! hashed rank only while that rank stays under `load_cap` times its fair
//! share of in-flight requests, else the next rank in a per-conversation order
//! that does (consistent hashing with bounded loads). The choice is
//! remembered, so later turns keep the rank holding their prefix cache, and it
//! moves only when that rank holds more than `migrate_factor` times its share
//! and at least `migrate_min` requests, since moving re-prefills the history.
//! A binding idle for `idle_secs` is forgotten: by then the engine has likely
//! evicted the cache it was protecting.

use crate::config::DpConversationConfig;
use crate::workers::Worker;
use dashmap::DashMap;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

const SWEEP_EVERY: Duration = Duration::from_secs(60);

/// How a pick came about, for the debug log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binding {
    /// The conversation's remembered rank.
    Kept,
    /// A conversation seen for the first time, or after its binding expired.
    New,
    /// The remembered rank was overloaded, so the conversation moved.
    Migrated,
}

struct Bound {
    rank: u32,
    last_seen: Instant,
}

pub struct ConversationRanks {
    load_cap: f64,
    migrate_factor: f64,
    migrate_min: usize,
    idle: Duration,
    bound: DashMap<String, Bound>,
    last_sweep: Mutex<Instant>,
}

impl ConversationRanks {
    pub fn new(config: &DpConversationConfig) -> Self {
        Self {
            load_cap: config.load_cap,
            migrate_factor: config.migrate_factor,
            migrate_min: config.migrate_min,
            idle: Duration::from_secs(config.idle_secs),
            bound: DashMap::new(),
            last_sweep: Mutex::new(Instant::now()),
        }
    }

    /// The rank for `conversation` on `worker`, by this router's in-flight
    /// requests per rank; `None` for a single-rank worker.
    pub fn pick(&self, worker: &Worker, conversation: &str) -> Option<(u32, Binding)> {
        let ranks = worker.dp_ranks();
        if ranks <= 1 {
            return None;
        }
        let loads: Vec<usize> = (0..ranks)
            .map(|rank| worker.dp_rank_inflight(rank))
            .collect();
        Some(self.pick_at(&worker.url, conversation, &loads, Instant::now()))
    }

    fn pick_at(
        &self,
        worker_url: &str,
        conversation: &str,
        loads: &[usize],
        now: Instant,
    ) -> (u32, Binding) {
        let id = format!("{worker_url}\u{0}{conversation}");
        let total: usize = loads.iter().sum();
        let mut binding = Binding::New;
        if let Some(mut bound) = self.bound.get_mut(&id) {
            let fresh = now.saturating_duration_since(bound.last_seen) <= self.idle;
            if fresh && (bound.rank as usize) < loads.len() {
                let load = loads[bound.rank as usize];
                if load < self.migrate_min
                    || load < capacity(total, loads.len(), self.migrate_factor)
                {
                    bound.last_seen = now;
                    return (bound.rank, Binding::Kept);
                }
                binding = Binding::Migrated;
            }
        }
        let rank = bounded_rank(
            conversation,
            loads,
            capacity(total, loads.len(), self.load_cap),
        );
        self.bound.insert(
            id,
            Bound {
                rank,
                last_seen: now,
            },
        );
        self.sweep(now);
        (rank, binding)
    }

    /// Drops idle bindings, at most once per [`SWEEP_EVERY`].
    fn sweep(&self, now: Instant) {
        let Some(mut last) = self.last_sweep.try_lock() else {
            return;
        };
        if now.saturating_duration_since(*last) < SWEEP_EVERY {
            return;
        }
        *last = now;
        drop(last);
        let idle = self.idle;
        self.bound
            .retain(|_, bound| now.saturating_duration_since(bound.last_seen) <= idle);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.bound.len()
    }
}

/// Requests a rank may hold, counting the one being placed, before it is full:
/// `factor` times the fair share, rounded up. With `factor >= 1` some rank is
/// always under it, since not every rank can exceed the mean.
fn capacity(total: usize, ranks: usize, factor: f64) -> usize {
    (factor * (total + 1) as f64 / ranks as f64).ceil() as usize
}

fn bounded_rank(conversation: &str, loads: &[usize], cap: usize) -> u32 {
    probe_order(conversation, loads.len() as u32)
        .into_iter()
        .find(|&rank| loads[rank as usize] < cap)
        .unwrap_or_else(|| {
            (0..loads.len() as u32)
                .min_by_key(|&rank| loads[rank as usize])
                .unwrap_or(0)
        })
}

/// The hashed rank first, mapped exactly as `select_dp_rank` maps a key, so an
/// unloaded fleet places each conversation where plain hashing would; then the
/// other ranks in a per-conversation rendezvous order, so one rank's spills
/// spread over the rest instead of all landing on its neighbour.
fn probe_order(conversation: &str, ranks: u32) -> Vec<u32> {
    let primary = (hash64(conversation.as_bytes()) % u64::from(ranks)) as u32;
    let mut rest: Vec<(u64, u32)> = (0..ranks)
        .filter(|&rank| rank != primary)
        .map(|rank| {
            (
                hash64(format!("{conversation}\u{0}{rank}").as_bytes()),
                rank,
            )
        })
        .collect();
    rest.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    std::iter::once(primary)
        .chain(rest.into_iter().map(|(_, rank)| rank))
        .collect()
}

fn hash64(bytes: &[u8]) -> u64 {
    let digest = Sha256::digest(bytes);
    u64::from_be_bytes(digest[..8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: &str = "http://w";

    fn ranks(load_cap: f64, migrate_factor: f64, idle_secs: u64) -> ConversationRanks {
        ConversationRanks::new(&DpConversationConfig {
            load_cap,
            migrate_factor,
            migrate_min: DpConversationConfig::default().migrate_min,
            idle_secs,
        })
    }

    fn defaults() -> ConversationRanks {
        ConversationRanks::new(&DpConversationConfig::default())
    }

    fn hashed(conversation: &str) -> u32 {
        (hash64(conversation.as_bytes()) % 4) as u32
    }

    #[test]
    fn an_idle_fleet_places_conversations_as_plain_hashing_does() {
        let picker = defaults();
        let now = Instant::now();
        for i in 0..200 {
            let key = format!("conv:{i}");
            assert_eq!(
                picker.pick_at(W, &key, &[0; 4], now),
                (hashed(&key), Binding::New)
            );
        }
    }

    #[test]
    fn probe_order_starts_at_the_hashed_rank_and_visits_every_rank() {
        for i in 0..50 {
            let key = format!("conv:{i}");
            let mut order = probe_order(&key, 4);
            assert_eq!(order[0], hashed(&key));
            order.sort_unstable();
            assert_eq!(order, vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn new_conversations_never_push_a_rank_past_the_cap() {
        // Conversations arrive and stay in flight; keys are drawn so that plain
        // hashing would favour some ranks.
        let picker = defaults();
        let now = Instant::now();
        let mut loads = [0usize; 4];
        for i in 0..400 {
            let total: usize = loads.iter().sum();
            let cap = capacity(total, 4, 1.25);
            let (rank, binding) = picker.pick_at(W, &format!("conv:{i}"), &loads, now);
            assert_eq!(binding, Binding::New);
            assert!(loads[rank as usize] < cap, "{loads:?} cap {cap}");
            loads[rank as usize] += 1;
        }
        assert!(*loads.iter().max().unwrap() <= 125, "{loads:?}");
    }

    #[test]
    fn a_skewed_fleet_sends_new_conversations_elsewhere() {
        let picker = defaults();
        let now = Instant::now();
        let key = (0..)
            .map(|i| format!("conv:{i}"))
            .find(|key| hashed(key) == 0)
            .unwrap();
        // Rank 0 at 20 of 26 in flight: cap is ceil(1.25 * 27 / 4) = 9.
        let (rank, _) = picker.pick_at(W, &key, &[20, 2, 2, 2], now);
        assert_ne!(rank, 0);
    }

    #[test]
    fn later_turns_keep_their_rank() {
        let picker = defaults();
        let now = Instant::now();
        let (rank, binding) = picker.pick_at(W, "conv:a", &[0; 4], now);
        assert_eq!(binding, Binding::New);
        // The rank got busier than the others, but not twice its share.
        let mut loads = [5usize; 4];
        loads[rank as usize] = 12;
        assert_eq!(
            picker.pick_at(W, "conv:a", &loads, now),
            (rank, Binding::Kept)
        );
    }

    #[test]
    fn an_overloaded_rank_sheds_its_conversations_once() {
        let picker = defaults();
        let now = Instant::now();
        let (rank, _) = picker.pick_at(W, "conv:a", &[0; 4], now);
        let mut loads = [2usize; 4];
        loads[rank as usize] = 30; // 36 in flight: migrate cap ceil(2 * 37 / 4) = 19
        let (moved, binding) = picker.pick_at(W, "conv:a", &loads, now);
        assert_eq!(binding, Binding::Migrated);
        assert_ne!(moved, rank);
        // The new rank sticks, even once the old one cools down.
        assert_eq!(
            picker.pick_at(W, "conv:a", &[0; 4], now),
            (moved, Binding::Kept)
        );
    }

    #[test]
    fn light_load_never_migrates() {
        let picker = defaults();
        let now = Instant::now();
        let (rank, _) = picker.pick_at(W, "conv:a", &[0; 4], now);
        let mut loads = [0usize; 4];
        loads[rank as usize] = DpConversationConfig::default().migrate_min - 1;
        assert_eq!(
            picker.pick_at(W, "conv:a", &loads, now),
            (rank, Binding::Kept)
        );
    }

    #[test]
    fn workers_keep_separate_bindings() {
        let picker = defaults();
        let now = Instant::now();
        let (rank, _) = picker.pick_at("http://a", "conv:a", &[0; 4], now);
        let mut loads = [0usize; 4];
        loads[rank as usize] = 40;
        // Same conversation on another worker: placed fresh, away from the full rank.
        let (other, binding) = picker.pick_at("http://b", "conv:a", &loads, now);
        assert_eq!(binding, Binding::New);
        assert_ne!(other, rank);
    }

    #[test]
    fn idle_bindings_expire_and_are_swept() {
        let picker = ranks(1.25, 2.0, 10);
        let start = Instant::now();
        let (rank, _) = picker.pick_at(W, "conv:a", &[0; 4], start);
        assert_eq!(
            picker.pick_at(W, "conv:a", &[0; 4], start + Duration::from_secs(5)),
            (rank, Binding::Kept)
        );
        let later = start + Duration::from_secs(16);
        assert_eq!(picker.pick_at(W, "conv:a", &[0; 4], later).1, Binding::New);
        // A sweep, once due, drops bindings idle past the limit.
        picker.pick_at(W, "conv:b", &[0; 4], later);
        assert_eq!(picker.len(), 2);
        picker.pick_at(
            W,
            "conv:c",
            &[0; 4],
            later + SWEEP_EVERY + Duration::from_secs(11),
        );
        assert_eq!(picker.len(), 1);
    }

    #[test]
    fn capacity_counts_the_request_being_placed() {
        assert_eq!(capacity(0, 4, 1.25), 1);
        assert_eq!(capacity(3, 4, 1.25), 2);
        assert_eq!(capacity(39, 4, 1.25), 13);
        assert_eq!(capacity(39, 4, 2.0), 20);
    }
}
