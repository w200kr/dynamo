// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result};
use etcd_client::ConnectOptions;
use parking_lot::{Mutex as SyncMutex, RwLock};
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio::{
    sync::{Mutex, RwLock as AsyncRwLock, RwLockReadGuard, RwLockWriteGuard},
    time::sleep,
};

/// Largest etcd response the KV and watch clients decode. tonic defaults to 4 MiB, which the
/// model-card prefix passes near 2,000 workers (about 2 KB per card); every model registration
/// reads that prefix, so all later workers then fail. Matches etcd's Go client (`math.MaxInt32`).
const MAX_DECODING_MESSAGE_SIZE: usize = i32::MAX as usize;

/// Deleted keys that [`LeasedKeys`] remembers before [`Connector::drop_forgotten`] clears them.
const FORGOTTEN_BACKLOG: usize = 64;

/// A key this process wrote or deleted under its primary lease.
struct LeasedKey {
    /// etcd revision of the last write or delete recorded for the key. Two operations on one
    /// key that overlap are recorded in the order of their answers, which need not be the
    /// order etcd applied them in; the revision is that order.
    revision: i64,
    /// The value last written, `None` once the key was deleted.
    value: Option<Vec<u8>>,
}

/// The record behind [`Connector::leased_entries`].
#[derive(Default)]
struct LeasedKeys {
    keys: HashMap<String, LeasedKey>,
    /// How many of `keys` are deleted ones. They are kept only for as long as a write that
    /// etcd applied before the delete may still be recorded after it.
    forgotten: usize,
}

impl LeasedKeys {
    /// etcd applied a write of `key` at `revision` (`None`: not known, taken as the latest).
    fn written(&mut self, key: &str, value: &[u8], revision: Option<i64>) {
        match self.keys.get_mut(key) {
            Some(entry) if revision.is_some_and(|revision| revision < entry.revision) => {}
            Some(entry) => {
                if entry.value.replace(value.to_vec()).is_none() {
                    self.forgotten -= 1;
                }
                entry.revision = revision.unwrap_or(entry.revision);
            }
            None => {
                let entry = LeasedKey {
                    revision: revision.unwrap_or(0),
                    value: Some(value.to_vec()),
                };
                self.keys.insert(key.to_string(), entry);
            }
        }
    }

    /// A delete of `key` is about to be sent. Whatever becomes of it, the key is not put back
    /// unless it is written again.
    fn deleting(&mut self, key: &str) {
        if let Some(entry) = self.keys.get_mut(key)
            && entry.value.take().is_some()
        {
            self.forgotten += 1;
        }
    }

    /// etcd applied a delete of `key` at `revision` (`None`: not known, taken as the latest).
    fn deleted(&mut self, key: &str, revision: Option<i64>) {
        match self.keys.get_mut(key) {
            Some(entry) if revision.is_some_and(|revision| revision < entry.revision) => {}
            Some(entry) => {
                if entry.value.take().is_some() {
                    self.forgotten += 1;
                }
                entry.revision = revision.unwrap_or(entry.revision);
            }
            None => {
                let entry = LeasedKey {
                    revision: revision.unwrap_or(0),
                    value: None,
                };
                self.keys.insert(key.to_string(), entry);
                self.forgotten += 1;
            }
        }
    }

    /// Nothing is in flight: the deleted keys have nothing left to order, and the revisions
    /// need not outlive the etcd data they came from.
    fn settle(&mut self) {
        self.keys.retain(|_, entry| entry.value.is_some());
        self.keys.values_mut().for_each(|entry| entry.revision = 0);
        self.forgotten = 0;
    }
}

/// Manages ETCD client connections with reconnection support
pub struct Connector {
    /// The actual ETCD client, protected by RwLock for safe updates during reconnection
    /// WARNING: Do not recursively acquire a read lock when the current thread already holds one
    client: RwLock<etcd_client::Client>,
    /// Configuration for connecting to ETCD
    etcd_urls: Vec<String>,
    connect_options: Option<ConnectOptions>,
    /// Tracks the current backoff duration and last successful connect time
    /// The Mutex ensures only one reconnect operation runs at a time
    backoff_state: Mutex<BackoffState>,
    /// Keys this process wrote under its primary lease, with the value it last wrote.
    /// Used to put them back when the lease is granted again after etcd lost it
    /// (`ETCD_LEASE_LOSS_POLICY=reregister`). Values changed by other writers are not tracked.
    leased: SyncMutex<LeasedKeys>,
    /// Keeps the put-back after a lease loss apart from the writes and deletes that maintain
    /// `leased`: each of those holds it shared across its etcd call and the bookkeeping, the
    /// put-back holds it exclusively. Without it the put-back could write a key that was
    /// deleted, or an older value, after the newer operation.
    leased_gate: AsyncRwLock<()>,
}

impl Connector {
    /// Create a new connector with an established connection
    pub async fn new(
        etcd_urls: Vec<String>,
        connect_options: Option<ConnectOptions>,
    ) -> Result<Arc<Self>> {
        // Connect to ETCD
        let client = Self::connect(&etcd_urls, &connect_options).await?;

        Ok(Arc::new(Self {
            client: RwLock::new(client),
            etcd_urls,
            connect_options,
            backoff_state: Mutex::new(BackoffState::default()),
            leased: SyncMutex::new(LeasedKeys::default()),
            leased_gate: AsyncRwLock::new(()),
        }))
    }

    /// Connect to ETCD cluster
    async fn connect(
        etcd_urls: &[String],
        connect_options: &Option<ConnectOptions>,
    ) -> Result<etcd_client::Client> {
        etcd_client::Client::connect(etcd_urls.to_vec(), connect_options.clone())
            .await
            .with_context(|| {
                format!(
                    "Unable to connect to etcd server at {}. Check etcd server status",
                    etcd_urls.join(", ")
                )
            })
    }

    /// Get a clone of the current ETCD client
    pub fn get_client(&self) -> etcd_client::Client {
        self.client.read().clone()
    }

    /// Get a KV client for the current connection that accepts large range responses
    pub fn kv_client(&self) -> etcd_client::KvClient {
        self.get_client()
            .kv_client()
            .max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE)
    }

    /// Get a watch client for the current connection that accepts large watch responses
    pub fn watch_client(&self) -> etcd_client::WatchClient {
        self.get_client()
            .watch_client()
            .max_decoding_message_size(MAX_DECODING_MESSAGE_SIZE)
    }

    /// Reconnect to ETCD cluster with retry logic
    /// Respects the deadline and returns error if exceeded
    ///
    /// Backoff behavior:
    /// - Starts at 0 (immediate reconnect) if this is the first reconnect or enough time has passed
    ///   since the last reconnect
    /// - Increments exponentially for continuous failures
    /// - Resets to 0 only when: this is a new call AND current_time > last_connect_time + residual_backoff
    ///
    /// The mutex ensures only one reconnect operation runs at a time globally
    pub async fn reconnect(&self, deadline: std::time::Instant) -> Result<()> {
        let mut backoff_state = self.backoff_state.lock().await;

        tracing::warn!("Reconnecting to ETCD cluster at: {:?}", self.etcd_urls);
        backoff_state.attempt_reset();

        loop {
            backoff_state.apply_backoff(deadline).await;
            if std::time::Instant::now() >= deadline {
                anyhow::bail!("Unable to reconnect to ETCD cluster: deadline exceeded");
            }

            match Self::connect(&self.etcd_urls, &self.connect_options).await {
                Ok(new_client) => {
                    tracing::info!("Successfully reconnected to ETCD cluster");
                    // Update the client behind the lock
                    let mut client_guard = self.client.write();
                    *client_guard = new_client;
                    return Ok(());
                }
                Err(e) => {
                    tracing::warn!(
                        "Reconnection failed (remaining time: {:?}): {}",
                        deadline.saturating_duration_since(std::time::Instant::now()),
                        e
                    );
                }
            }
        }
    }

    /// Remember a key written under the primary lease, its value and the revision etcd
    /// applied the write at
    pub(crate) fn record_leased(&self, key: &str, value: &[u8], revision: Option<i64>) {
        self.leased.lock().written(key, value, revision);
    }

    /// Forget a key that is about to be deleted
    pub(crate) fn forget_leased(&self, key: &[u8]) {
        if let Ok(key) = std::str::from_utf8(key) {
            self.leased.lock().deleting(key);
        }
    }

    /// Remember the revision etcd applied a delete at, so that a write it applied earlier but
    /// that is recorded later does not bring the key back
    pub(crate) fn forget_leased_at(&self, key: &[u8], revision: Option<i64>) {
        if let Ok(key) = std::str::from_utf8(key) {
            self.leased.lock().deleted(key, revision);
        }
    }

    /// Drop the records of deleted keys once there are enough of them and no write or delete
    /// is in flight. Not to be called while holding [`Self::leased_write`].
    pub(crate) fn drop_forgotten(&self) {
        if self.leased.lock().forgotten < FORGOTTEN_BACKLOG {
            return;
        }
        // Every write and delete holds the gate from before its etcd call until it is recorded.
        if let Ok(_idle) = self.leased_gate.try_write() {
            self.leased.lock().settle();
        }
    }

    /// For the holder of [`Self::leased_restore`]: start the bookkeeping over. The lost lease
    /// may have gone with the whole etcd data, and a fresh etcd numbers its revisions anew.
    pub(crate) fn settle_leased(&self) {
        self.leased.lock().settle();
    }

    /// Held by a write or delete under the primary lease, from before its etcd call until
    /// after `record_leased` / `forget_leased`. Never taken while already held.
    pub(crate) async fn leased_write(&self) -> RwLockReadGuard<'_, ()> {
        self.leased_gate.read().await
    }

    /// Held while the keys are put back after a lease loss; `leased_entries` is exact for as
    /// long as it is held.
    pub(crate) async fn leased_restore(&self) -> RwLockWriteGuard<'_, ()> {
        self.leased_gate.write().await
    }

    /// Snapshot of the keys written under the primary lease
    pub(crate) fn leased_entries(&self) -> Vec<(String, Vec<u8>)> {
        self.leased
            .lock()
            .keys
            .iter()
            .filter_map(|(key, entry)| Some((key.clone(), entry.value.clone()?)))
            .collect()
    }

    /// Get the ETCD URLs
    pub fn etcd_urls(&self) -> &[String] {
        &self.etcd_urls
    }

    /// Get the connection options
    pub fn connect_options(&self) -> &Option<ConnectOptions> {
        &self.connect_options
    }
}

#[derive(Debug)]
struct BackoffState {
    /// Initial backoff duration for reconnection attempts
    pub initial_backoff: Duration,
    /// Minimum backoff duration for reconnection attempts
    pub min_backoff: Duration,
    /// Maximum backoff duration for reconnection attempts
    pub max_backoff: Duration,
    /// Current backoff duration (starts at 0 for immediate reconnect)
    current_backoff: Duration,
    /// Last time a connection establishment was attempted
    last_connect_attempt: std::time::Instant,
}

impl Default for BackoffState {
    fn default() -> Self {
        Self {
            initial_backoff: Duration::from_millis(500),
            min_backoff: Duration::from_millis(50),
            max_backoff: Duration::from_secs(5),
            current_backoff: Duration::ZERO,
            last_connect_attempt: std::time::Instant::now(),
        }
    }
}

impl BackoffState {
    /// Reset backoff to 0 if enough time has passed since the last connection
    pub fn attempt_reset(&mut self) {
        if std::time::Instant::now() > self.last_connect_attempt + self.current_backoff {
            tracing::debug!("Resetting backoff to 0 (first reconnect or enough time has passed)");
            self.current_backoff = Duration::ZERO;
        }
    }

    /// Apply backoff and update backoff state for possible next connection attempt
    pub async fn apply_backoff(&mut self, deadline: std::time::Instant) {
        if self.current_backoff > Duration::ZERO {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let backoff = std::cmp::min(self.current_backoff, remaining / 2);
            let backoff = std::cmp::min(backoff, self.max_backoff);
            let backoff = std::cmp::max(backoff, self.min_backoff);
            self.current_backoff = backoff * 2;

            tracing::debug!(
                "Applying backoff of {:?} (remaining time: {:?})",
                backoff,
                remaining
            );
            sleep(backoff).await;
        } else {
            self.current_backoff = self.initial_backoff;
        }
        self.last_connect_attempt = std::time::Instant::now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recorded(leased: &LeasedKeys, key: &str) -> Option<Vec<u8>> {
        leased.keys.get(key).and_then(|entry| entry.value.clone())
    }

    /// Two operations on one key that overlap are recorded in the order of their answers. The
    /// record must end as etcd did, whichever answer comes first.
    #[test]
    fn overlapping_operations_end_as_etcd_applied_them() {
        // Written at revision 10, deleted at 11.
        let mut leased = LeasedKeys::default();
        leased.deleting("k");
        leased.written("k", b"v", Some(10));
        leased.deleted("k", Some(11));
        assert_eq!(recorded(&leased, "k"), None);

        let mut leased = LeasedKeys::default();
        leased.deleting("k");
        leased.deleted("k", Some(11));
        leased.written("k", b"v", Some(10));
        assert_eq!(recorded(&leased, "k"), None);

        // Deleted at 11, written at 12.
        let mut leased = LeasedKeys::default();
        leased.written("k", b"old", Some(5));
        leased.deleting("k");
        leased.deleted("k", Some(11));
        leased.written("k", b"v", Some(12));
        assert_eq!(recorded(&leased, "k"), Some(b"v".to_vec()));

        let mut leased = LeasedKeys::default();
        leased.written("k", b"old", Some(5));
        leased.deleting("k");
        leased.written("k", b"v", Some(12));
        leased.deleted("k", Some(11));
        assert_eq!(recorded(&leased, "k"), Some(b"v".to_vec()));
        assert_eq!(leased.forgotten, 0);

        // Written at 10 and at 11.
        let mut leased = LeasedKeys::default();
        leased.written("k", b"newer", Some(11));
        leased.written("k", b"older", Some(10));
        assert_eq!(recorded(&leased, "k"), Some(b"newer".to_vec()));
    }

    #[test]
    fn a_delete_that_was_sent_is_not_put_back_without_an_answer() {
        let mut leased = LeasedKeys::default();
        leased.written("k", b"v", Some(10));
        leased.deleting("k");
        assert_eq!(recorded(&leased, "k"), None);
        assert_eq!(leased.forgotten, 1);

        // Written again later, it is back.
        leased.written("k", b"w", Some(12));
        assert_eq!(recorded(&leased, "k"), Some(b"w".to_vec()));
        assert_eq!(leased.forgotten, 0);
    }

    #[test]
    fn settling_drops_deleted_keys_and_starts_the_revisions_over() {
        let mut leased = LeasedKeys::default();
        leased.written("a", b"1", Some(100));
        leased.written("b", b"2", Some(101));
        leased.deleted("b", Some(102));
        leased.deleted("c", Some(103));
        assert_eq!(leased.forgotten, 2);

        leased.settle();
        assert_eq!(leased.keys.len(), 1);
        assert_eq!(leased.forgotten, 0);

        // An etcd that starts over numbers its revisions from the beginning.
        leased.written("a", b"3", Some(2));
        assert_eq!(recorded(&leased, "a"), Some(b"3".to_vec()));
    }
}
