// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::connector::Connector;
use crate::config::environment_names::etcd as env_etcd;
use crate::runtime::Runtime;
use etcd_client::{LeaseGrantOptions, LeaseKeepAliveStream, LeaseKeeper, PutOptions};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// How far ahead the reconnect deadline is pushed when the policy keeps retrying.
const RETRY_HORIZON: Duration = Duration::from_secs(365 * 24 * 3600);
/// Shortest wait between two heartbeats once the local deadline has passed (retrying policies only).
const MIN_RENEWAL_INTERVAL: Duration = Duration::from_millis(500);
/// Restore attempts in a row that etcd may refuse (see [`is_refusal`]) before the runtime gives
/// up. With the reconnect backoff between attempts this is about the default lease TTL.
const MAX_REFUSED_RESTORE_ATTEMPTS: u32 = 10;
/// Longest wait for the revoke that follows an abandoned restore.
const ABANDON_REVOKE_TIMEOUT: Duration = Duration::from_secs(5);

/// What the keep-alive task does when the primary lease cannot be renewed in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LeaseLossPolicy {
    /// Shut the runtime down once the lease TTL has passed without a renewal, even when etcd
    /// is reachable again at that moment. This is the default and the historical contract.
    Shutdown,
    /// Keep reconnecting past the TTL. etcd is the authority: the runtime is shut down only
    /// when etcd answers that the lease no longer exists.
    Retry,
    /// Like `Retry`, and when etcd answers that the lease no longer exists, grant it again
    /// under the same id and put back the keys this process wrote under it. The instance id
    /// (the lease id) and every registration key stay the same. The runtime is still shut down
    /// when etcd keeps refusing the restore itself.
    ///
    /// Only keys written through the `kv_*` methods of the etcd client are put back. A lock
    /// taken under the primary lease (`DistributedRWLock`, `Client::lock`) is not: once the
    /// lease was lost another process may hold it, so its holder must not rely on it across
    /// a lease loss.
    Reregister,
}

impl LeaseLossPolicy {
    pub(crate) fn from_env() -> Self {
        Self::from_value(
            std::env::var(env_etcd::ETCD_LEASE_LOSS_POLICY)
                .ok()
                .as_deref(),
        )
    }

    fn from_value(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("shutdown") => Self::Shutdown,
            Some("retry") => Self::Retry,
            Some("reregister") => Self::Reregister,
            Some(other) => {
                tracing::warn!(
                    "Invalid {}='{}' (expected shutdown, retry or reregister). Falling back to shutdown.",
                    env_etcd::ETCD_LEASE_LOSS_POLICY,
                    other
                );
                Self::Shutdown
            }
        }
    }

    fn keeps_retrying(self) -> bool {
        self != Self::Shutdown
    }
}

/// Create an etcd lease with the given TTL, tie its lifetime to the [`Runtime`],
/// spawn a keep-alive task, and return the lease id (u64).
///
/// Note: this function spawns a background task that maintains the lease until the runtime is
/// shut down or an unrecoverable error occurs. On an unrecoverable error the runtime is shut
/// down, honoring the contract that a lost lease shuts the worker down. What counts as
/// unrecoverable is set by [`LeaseLossPolicy`].
pub async fn create_lease(
    connector: Arc<Connector>,
    ttl: u64,
    runtime: Runtime,
) -> anyhow::Result<u64> {
    let token = runtime.primary_token();
    if token.is_cancelled() {
        anyhow::bail!("lease creation cancelled");
    }

    let mut lease_client = connector.get_client().lease_client();
    let lease = lease_client.grant(ttl as i64, None).await?;

    let id = lease.id() as u64;
    if token.is_cancelled() {
        if let Err(e) = lease_client.revoke(id as i64).await {
            tracing::warn!(
                lease_id = id,
                error = %e,
                "Failed to revoke lease after cancellation during creation"
            );
        }
        anyhow::bail!("lease creation cancelled");
    }

    let ttl = lease.ttl() as u64;
    let child = token.child_token();
    let policy = LeaseLossPolicy::from_env();
    if policy.keeps_retrying() {
        tracing::info!(lease_id = id, ?policy, "etcd lease loss policy");
    }

    tokio::spawn(async move {
        match keep_alive(connector, id, ttl, child, policy).await {
            Ok(_) => tracing::trace!("keep alive task exited successfully"),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    "Unable to maintain lease. Check etcd server status"
                );
                // Phased shutdown (endpoint drain -> backend teardown), not a
                // bare primary-token cancel, so teardown is ordered.
                runtime.shutdown();
            }
        }
    });

    Ok(id)
}

/// How a keep-alive stream ended.
enum StreamEnd {
    /// Recoverable error such as stream closure: establish a new stream.
    Reconnect,
    /// The cancellation token fired and the lease was revoked.
    Cancelled,
    /// etcd answered that the lease no longer exists (only under [`LeaseLossPolicy::Reregister`]).
    LeaseGone,
}

/// Task to keep leases alive with reconnection support.
///
/// If this task returns an error, the cancellation token will be invoked on the runtime.
async fn keep_alive(
    connector: Arc<Connector>,
    lease_id: u64,
    ttl: u64,
    token: CancellationToken,
    policy: LeaseLossPolicy,
) -> anyhow::Result<()> {
    // Deadline when the lease expires
    let mut deadline = Instant::now() + Duration::from_secs(ttl);

    loop {
        // Try to establish or re-establish the keep-alive stream
        let (sender, receiver) =
            match new_keep_alive_stream(&connector, lease_id, ttl, &mut deadline, &token, policy)
                .await?
            {
                Some(stream) => stream,
                None => break, // cancelled
            };

        // Keep-alive loop with the established stream
        match keep_alive_with_stream(
            &connector,
            sender,
            receiver,
            lease_id,
            &mut deadline,
            &token,
            policy,
        )
        .await?
        {
            StreamEnd::Reconnect => {}
            StreamEnd::Cancelled => break,
            StreamEnd::LeaseGone => {
                if !restore_lease(&connector, lease_id, ttl, &token).await? {
                    break; // cancelled
                }
                deadline = Instant::now() + Duration::from_secs(ttl);
            }
        }
    }
    Ok(())
}

/// True when etcd answered a keep-alive with "this lease does not exist" (TTL <= 0), as opposed
/// to a transport or availability error. `LeaseClient::keep_alive` reports the first response
/// of a new stream this way.
fn is_lease_not_found(error: &etcd_client::Error) -> bool {
    matches!(error, etcd_client::Error::LeaseKeepAliveError(message) if message == "lease not found")
}

/// Establish a new keep-alive stream with automatic retry and reconnection.
///
/// Returns:
///     `Ok(Some((LeaseKeeper, LeaseKeepAliveStream)))` on success.
///     `Ok(None)` if cancelled.
///     `Err` for unrecoverable errors such as deadline exceeded.
async fn new_keep_alive_stream(
    connector: &Arc<Connector>,
    lease_id: u64,
    ttl: u64,
    deadline: &mut Instant,
    token: &CancellationToken,
    policy: LeaseLossPolicy,
) -> anyhow::Result<Option<(LeaseKeeper, LeaseKeepAliveStream)>> {
    loop {
        let mut lease_client = connector.get_client().lease_client();
        match lease_client.keep_alive(lease_id as i64).await {
            Ok((sender, receiver)) => {
                tracing::debug!(lease_id, "Established keep-alive stream");
                return Ok(Some((sender, receiver))); // success
            }
            Err(e) if policy.keeps_retrying() && is_lease_not_found(&e) => {
                // etcd is reachable and says the lease is gone; reconnecting cannot bring it back.
                tracing::error!(lease_id, "Keep-alive lease expired");
                if policy != LeaseLossPolicy::Reregister {
                    anyhow::bail!(
                        "Unable to maintain lease - expired or revoked. Check etcd server status"
                    );
                }
                if !restore_lease(connector, lease_id, ttl, token).await? {
                    return Ok(None); // cancelled
                }
                *deadline = Instant::now() + Duration::from_secs(ttl);
            }
            Err(e) => {
                tracing::warn!(lease_id, error = %e, "Failed to establish keep-alive stream");

                // Under the default policy the lease TTL bounds the reconnection; the retrying
                // policies leave the verdict to etcd and keep trying.
                let reconnect_deadline = if policy.keeps_retrying() {
                    Instant::now() + RETRY_HORIZON
                } else {
                    *deadline
                };

                // Try to reconnect with the deadline, but also check for cancellation
                tokio::select! {
                    biased;

                    reconnect_result = connector.reconnect(reconnect_deadline) => {
                        match reconnect_result {
                            Err(e) => return Err(e), // cannot reconnect
                            _ => continue, // retry
                        }
                    }

                    _ = token.cancelled() => {
                        tracing::debug!(lease_id, "Cancellation token triggered during reconnection");
                        return Ok(None); // cancelled
                    }
                }
            }
        };
    }
}

/// Keep-alive loop that maintains the lease using the provided sender and receiver.
///
/// Returns:
///     `Ok(StreamEnd::Reconnect)` for recoverable errors such as stream closure that warrant
///     reconnection attempts.
///     `Ok(StreamEnd::Cancelled)` if cancelled.
///     `Ok(StreamEnd::LeaseGone)` if the lease expired and the policy asks to grant it again.
///     `Err` for unrecoverable errors such as lease already expired.
async fn keep_alive_with_stream(
    connector: &Arc<Connector>,
    mut sender: LeaseKeeper,
    mut receiver: LeaseKeepAliveStream,
    lease_id: u64,
    deadline: &mut Instant,
    token: &CancellationToken,
    policy: LeaseLossPolicy,
) -> anyhow::Result<StreamEnd> {
    loop {
        let mut next_renewal = deadline
            .saturating_duration_since(Instant::now())
            .div_f64(2.0);
        if policy.keeps_retrying() {
            // Past the local deadline the wait would be zero; do not flood the stream.
            next_renewal = next_renewal.max(MIN_RENEWAL_INTERVAL);
        }

        tokio::select! {
            biased;

            status = receiver.message() => {
                match status {
                    Ok(Some(resp)) => {
                        tracing::trace!(lease_id, "keep alive response received: {:?}", resp);
                        // Update deadline from response
                        let ttl = resp.ttl();
                        if ttl <= 0 {
                            tracing::error!(lease_id, "Keep-alive lease expired");
                            if policy == LeaseLossPolicy::Reregister {
                                return Ok(StreamEnd::LeaseGone);
                            }
                            anyhow::bail!("Unable to maintain lease - expired or revoked. Check etcd server status");
                        }
                        *deadline = Instant::now() + Duration::from_secs(ttl as u64);
                    }
                    Ok(None) => {
                        tracing::warn!(lease_id, "Keep-alive stream unexpectedly ended");
                        return Ok(StreamEnd::Reconnect); // Exit to reconnect
                    }
                    Err(e) => {
                        tracing::warn!(lease_id, error = %e, "Keep-alive stream error");
                        return Ok(StreamEnd::Reconnect); // Exit to reconnect
                    }
                }
            }

            _ = token.cancelled() => {
                tracing::debug!(lease_id, "cancellation token triggered; revoking lease");
                let mut lease_client = connector.get_client().lease_client();
                if let Err(e) = lease_client.revoke(lease_id as i64).await {
                    tracing::warn!(
                        lease_id,
                        error = %e,
                        "Failed to revoke lease during cancellation. Cleanup may be incomplete."
                    );
                }
                return Ok(StreamEnd::Cancelled);
            }

            _ = tokio::time::sleep(next_renewal) => {
                tracing::trace!(lease_id, "sending keep alive");
                if let Err(e) = sender.keep_alive().await {
                    tracing::warn!(
                        lease_id,
                        error = %e,
                        "Unable to send lease heartbeat. Check etcd server status"
                    );
                }
            }
        }
    }
}

/// True when etcd answered a restore step with a refusal of the request itself, which the same
/// request meets again on every retry, as opposed to etcd being unreachable, overloaded, out of
/// space or without a leader. A lease that expired during the put-back is not a refusal either: the
/// next attempt grants it again.
fn is_refusal(error: &etcd_client::Error) -> bool {
    matches!(
        error,
        etcd_client::Error::GRpcStatus(status) if matches!(
            status.code(),
            tonic::Code::InvalidArgument | tonic::Code::PermissionDenied | tonic::Code::OutOfRange
        )
    )
}

/// Grant the lost lease again under the same id and put back every key this process wrote
/// under it (see [`Connector::leased_entries`]).
///
/// An unreachable etcd is retried until the restore succeeds or is cancelled. A refusal (see
/// [`is_refusal`]) cannot be retried away: after [`MAX_REFUSED_RESTORE_ATTEMPTS`] refusals in a
/// row the restore gives up, which shuts the runtime down as the default policy does. Neither
/// a cancelled nor an abandoned restore leaves the lease behind.
///
/// Returns:
///     `Ok(true)` once the lease exists again and all keys are back.
///     `Ok(false)` if cancelled.
///     `Err` if etcd keeps refusing the restore.
async fn restore_lease(
    connector: &Arc<Connector>,
    lease_id: u64,
    ttl: u64,
    token: &CancellationToken,
) -> anyhow::Result<bool> {
    tracing::warn!(
        lease_id,
        "Lease no longer exists in etcd; granting it again under the same id"
    );
    let mut refused = 0;
    loop {
        tokio::select! {
            biased;

            _ = token.cancelled() => {
                abandon_lease(connector, lease_id).await;
                return Ok(false);
            }

            result = put_back(connector, lease_id, ttl) => match result {
                Ok(restored) => {
                    tracing::info!(lease_id, keys = restored, "Lease granted again and keys restored");
                    return Ok(true);
                }
                Err(e) => {
                    refused = if is_refusal(&e) { refused + 1 } else { 0 };
                    if refused >= MAX_REFUSED_RESTORE_ATTEMPTS {
                        abandon_lease(connector, lease_id).await;
                        anyhow::bail!(
                            "Unable to restore lease - etcd refused it {refused} times in a row: {e}"
                        );
                    }
                    tracing::warn!(lease_id, error = %e, refused, "Failed to restore lease; retrying");
                }
            }
        }

        tokio::select! {
            biased;

            _ = token.cancelled() => {
                abandon_lease(connector, lease_id).await;
                return Ok(false);
            }

            reconnect_result = connector.reconnect(Instant::now() + RETRY_HORIZON) => reconnect_result?,
        }
    }
}

/// One restore attempt: grant the lease, then put the recorded keys back.
async fn put_back(
    connector: &Arc<Connector>,
    lease_id: u64,
    ttl: u64,
) -> Result<usize, etcd_client::Error> {
    // No write or delete under the lease runs between here and the last put, so the recorded
    // keys do not change underneath and no put lands after a newer write or delete.
    let _gate = connector.leased_restore().await;

    let mut lease_client = connector.get_client().lease_client();
    let options = LeaseGrantOptions::new().with_id(lease_id as i64);
    let mut renewed = Instant::now();
    match lease_client.grant(ttl as i64, Some(options)).await {
        Ok(_) => {}
        // An earlier attempt granted it and failed on a later step; how much of its TTL is
        // left is unknown.
        Err(e) if e.to_string().contains("lease already exists") => {
            lease_client.keep_alive(lease_id as i64).await?;
            renewed = Instant::now();
        }
        Err(e) => return Err(e),
    }

    // Nothing else keeps the lease alive until the caller is back on a keep-alive stream, and
    // many keys can take longer to put back than a short TTL lasts.
    let renew_every = Duration::from_secs(ttl) / 3;
    connector.settle_leased();
    let entries = connector.leased_entries();
    let restored = entries.len();
    let mut kv_client = connector.kv_client();
    for (key, value) in entries {
        if renewed.elapsed() >= renew_every {
            // Opening a keep-alive stream sends one heartbeat and waits for its answer.
            lease_client.keep_alive(lease_id as i64).await?;
            renewed = Instant::now();
        }
        let options = PutOptions::new().with_lease(lease_id as i64);
        kv_client.put(key, value, Some(options)).await?;
    }
    Ok(restored)
}

/// Revoke the lease after a restore was cancelled or given up, so that whatever an attempt
/// granted and put back does not stay registered for a full TTL. Best effort: etcd may be
/// unreachable, and the lease may not exist.
async fn abandon_lease(connector: &Arc<Connector>, lease_id: u64) {
    let mut lease_client = connector.get_client().lease_client();
    match tokio::time::timeout(ABANDON_REVOKE_TIMEOUT, lease_client.revoke(lease_id as i64)).await {
        Ok(Ok(_)) => tracing::debug!(lease_id, "Revoked the lease of an abandoned restore"),
        Ok(Err(e)) => {
            tracing::debug!(lease_id, error = %e, "No lease revoked after an abandoned restore")
        }
        Err(_) => tracing::warn!(
            lease_id,
            "Timed out revoking the lease of an abandoned restore"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lease-loss teardown path (`runtime.shutdown()`) must be phased:
    /// Phase 1 cancels the endpoint token promptly, but Phase 3 (primary token
    /// + backend teardown) waits for outstanding graceful tasks.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lease_loss_shutdown_is_phased() {
        let runtime = Runtime::from_current().unwrap();

        // Stands in for a serving endpoint; Phase 1 cancels the endpoint
        // shutdown token, cascading to this child.
        let endpoint_token = runtime.child_token();
        let primary_token = runtime.primary_token();

        // Hold a graceful task so Phase 2 cannot advance to Phase 3 yet.
        let guard = runtime.graceful_shutdown_tracker().register_task();

        runtime.shutdown();

        // Phase 1 cancels the endpoint token promptly.
        tokio::time::timeout(Duration::from_secs(5), endpoint_token.cancelled())
            .await
            .expect("Phase 1 must cancel the endpoint token on lease loss");

        // While the graceful task is outstanding, Phase 3 must not have torn
        // down the primary token. A bare-cancel regression fails this assert.
        assert!(
            !primary_token.is_cancelled(),
            "primary token must not be cancelled while a graceful task is outstanding"
        );

        // Releasing the task lets Phase 3 proceed and cancel the primary token.
        drop(guard);
        tokio::time::timeout(Duration::from_secs(5), primary_token.cancelled())
            .await
            .expect("Phase 3 must cancel the primary token once graceful tasks complete");
    }

    #[test]
    fn lease_loss_policy_parses_and_defaults_to_shutdown() {
        assert_eq!(LeaseLossPolicy::from_value(None), LeaseLossPolicy::Shutdown);
        assert_eq!(
            LeaseLossPolicy::from_value(Some("")),
            LeaseLossPolicy::Shutdown
        );
        assert_eq!(
            LeaseLossPolicy::from_value(Some("shutdown")),
            LeaseLossPolicy::Shutdown
        );
        assert_eq!(
            LeaseLossPolicy::from_value(Some(" Retry ")),
            LeaseLossPolicy::Retry
        );
        assert_eq!(
            LeaseLossPolicy::from_value(Some("reregister")),
            LeaseLossPolicy::Reregister
        );
        assert_eq!(
            LeaseLossPolicy::from_value(Some("bogus")),
            LeaseLossPolicy::Shutdown
        );
    }

    #[test]
    fn only_a_lease_not_found_answer_counts_as_lease_gone() {
        let gone = etcd_client::Error::LeaseKeepAliveError("lease not found".to_string());
        let closed = etcd_client::Error::LeaseKeepAliveError("channel closed".to_string());
        assert!(is_lease_not_found(&gone));
        assert!(!is_lease_not_found(&closed));
    }

    #[test]
    fn only_a_refused_request_counts_as_a_refusal() {
        let status = |status: tonic::Status| etcd_client::Error::GRpcStatus(status);
        assert!(is_refusal(&status(tonic::Status::invalid_argument(
            "etcdserver: key is not provided"
        ))));
        assert!(is_refusal(&status(tonic::Status::permission_denied(
            "etcdserver: permission denied"
        ))));
        // Unreachable, overloaded, leaderless or expired: the next attempt may succeed.
        assert!(!is_refusal(&status(tonic::Status::unavailable(
            "etcdserver: request timed out"
        ))));
        assert!(!is_refusal(&status(tonic::Status::resource_exhausted(
            "etcdserver: too many requests"
        ))));
        assert!(!is_refusal(&status(tonic::Status::unauthenticated(
            "etcdserver: invalid auth token"
        ))));
        assert!(!is_refusal(&status(tonic::Status::not_found(
            "etcdserver: requested lease not found"
        ))));
        assert!(!is_refusal(&etcd_client::Error::LeaseKeepAliveError(
            "lease not found".to_string()
        )));
    }
}

#[cfg(feature = "testing-etcd")]
#[cfg(test)]
mod etcd_tests {
    use super::*;
    use crate::transports::etcd::Client;
    use etcd_client::GetOptions;
    use std::collections::HashMap;
    use std::mem::ManuallyDrop;

    const ETCD_URL: &str = "http://localhost:2379";

    /// A client whose primary lease has no keep-alive task: the test decides when the lease is
    /// lost and when it is restored.
    async fn client_with_unattended_lease(ttl: i64) -> ManuallyDrop<Client> {
        let connector = Connector::new(vec![ETCD_URL.to_string()], None)
            .await
            .unwrap();
        let lease = connector
            .get_client()
            .lease_client()
            .grant(ttl, None)
            .await
            .unwrap();
        // Not dropped: a runtime must not be dropped inside an async context.
        ManuallyDrop::new(Client {
            connector,
            primary_lease: lease.id() as u64,
            runtime: Runtime::from_current().unwrap(),
            rt: Arc::new(
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap(),
            ),
        })
    }

    fn unique_prefix() -> String {
        format!("test/lease-restore/{}/", uuid::Uuid::new_v4())
    }

    /// What etcd does when the lease expires: the lease and every key under it are gone.
    async fn lose_lease(client: &Client) {
        let _ = client
            .connector
            .get_client()
            .lease_client()
            .revoke(client.lease_id() as i64)
            .await;
    }

    async fn lease_exists(client: &Client) -> bool {
        client
            .connector
            .get_client()
            .lease_client()
            .time_to_live(client.lease_id() as i64, None)
            .await
            .map(|response| response.ttl() > 0)
            .unwrap_or(false)
    }

    async fn key_count(client: &Client, prefix: &str) -> i64 {
        let options = GetOptions::new().with_prefix().with_count_only();
        client
            .connector
            .kv_client()
            .get(prefix, Some(options))
            .await
            .unwrap()
            .count()
    }

    fn spawn_restore(
        client: &Client,
        ttl: u64,
        token: &CancellationToken,
    ) -> tokio::task::JoinHandle<anyhow::Result<bool>> {
        let connector = client.connector.clone();
        let lease_id = client.lease_id();
        let token = token.clone();
        tokio::spawn(async move { restore_lease(&connector, lease_id, ttl, &token).await })
    }

    /// A key deleted while the keys are being put back stays deleted.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn restore_does_not_put_back_a_key_deleted_meanwhile() {
        const KEYS: usize = 1000;
        let client = client_with_unattended_lease(60).await;
        let prefix = unique_prefix();
        let keys: Vec<String> = (0..KEYS).map(|i| format!("{prefix}{i:05}")).collect();
        for key in &keys {
            client.kv_put(key, b"v1", None).await.unwrap();
        }
        lose_lease(&client).await;
        assert_eq!(key_count(&client, &prefix).await, 0);

        let restore = spawn_restore(&client, 60, &CancellationToken::new());
        for key in &keys {
            client.kv_delete(key.as_str(), None).await.unwrap();
        }
        let restored = restore.await.unwrap();

        let left = key_count(&client, &prefix).await;
        lose_lease(&client).await;
        assert!(matches!(restored, Ok(true)), "{restored:?}");
        assert_eq!(left, 0, "{left} of {KEYS} deleted keys were put back");
    }

    /// A value written while the keys are being put back is not replaced by the older one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn restore_does_not_put_back_an_older_value() {
        const KEYS: usize = 1000;
        let client = client_with_unattended_lease(60).await;
        let prefix = unique_prefix();
        let keys: Vec<String> = (0..KEYS).map(|i| format!("{prefix}{i:05}")).collect();
        for key in &keys {
            client.kv_put(key, b"v1", None).await.unwrap();
        }
        lose_lease(&client).await;

        let restore = spawn_restore(&client, 60, &CancellationToken::new());
        for key in &keys {
            // Until the lease is granted again etcd answers "requested lease not found".
            while client.kv_put(key, b"v2", None).await.is_err() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        let restored = restore.await.unwrap();

        let values = client.kv_get_prefix(&prefix).await.unwrap();
        let stale = values.iter().filter(|kv| kv.value() != b"v2").count();
        lose_lease(&client).await;
        assert!(matches!(restored, Ok(true)), "{restored:?}");
        assert_eq!(values.len(), KEYS);
        assert_eq!(
            stale, 0,
            "{stale} of {KEYS} keys went back to the older value"
        );
    }

    /// Putting the keys back may take longer than the lease TTL: the lease is renewed on the way.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn restore_outlasts_the_lease_ttl() {
        // The shortest TTL etcd grants with its default election timeout.
        const TTL: u64 = 2;
        const PROBE: u32 = 200;
        let client = client_with_unattended_lease(60).await;
        let prefix = unique_prefix();

        // Time a put, then record enough keys for the put-back to take about three TTLs.
        let started = Instant::now();
        for i in 0..PROBE {
            client
                .kv_put(format!("{prefix}probe/{i:03}"), b"v", None)
                .await
                .unwrap();
        }
        let per_put = started.elapsed() / PROBE;
        let keys = ((3 * TTL) as f64 / per_put.as_secs_f64()).ceil() as usize;
        let keys = keys.clamp(100, 500_000);
        println!("a put takes {per_put:?}; putting back {keys} keys under a {TTL} s lease");
        lose_lease(&client).await;
        for i in 0..keys {
            client
                .connector
                .record_leased(&format!("{prefix}{i:07}"), b"v", None);
        }

        let started = Instant::now();
        let restored = tokio::time::timeout(
            Duration::from_secs(60),
            restore_lease(
                &client.connector,
                client.lease_id(),
                TTL,
                &CancellationToken::new(),
            ),
        )
        .await;
        println!("restore returned after {:?}", started.elapsed());
        // The caller goes back on a keep-alive stream at once; so does the test.
        let renewed = client
            .connector
            .get_client()
            .lease_client()
            .keep_alive(client.lease_id() as i64)
            .await;
        let count = key_count(&client, &prefix).await;
        lose_lease(&client).await;
        assert!(matches!(restored, Ok(Ok(true))), "{restored:?}");
        assert!(renewed.is_ok(), "the lease did not survive the restore");
        assert_eq!(count, (keys + PROBE as usize) as i64);
    }

    /// A key that etcd refuses every time is not retried forever, and the lease is not left
    /// behind half restored.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn restore_gives_up_when_etcd_keeps_refusing() {
        let client = client_with_unattended_lease(60).await;
        let prefix = unique_prefix();
        client
            .kv_put(format!("{prefix}accepted"), b"v", None)
            .await
            .unwrap();
        lose_lease(&client).await;
        // etcd answers "key is not provided" to an empty key, however often it is asked.
        client.connector.record_leased("", b"v", None);

        // Ten refused attempts with the reconnect backoff in between take about half a minute.
        let restored = tokio::time::timeout(
            Duration::from_secs(90),
            restore_lease(
                &client.connector,
                client.lease_id(),
                60,
                &CancellationToken::new(),
            ),
        )
        .await;

        let left_behind = lease_exists(&client).await;
        lose_lease(&client).await;
        assert!(matches!(restored, Ok(Err(_))), "{restored:?}");
        assert!(!left_behind, "the abandoned restore left its lease behind");
    }

    /// A restore cancelled between two attempts does not leave the lease of the first behind.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cancelled_restore_leaves_no_lease_behind() {
        let client = client_with_unattended_lease(60).await;
        lose_lease(&client).await;
        // The first two attempts grant the lease and are refused at once; the third waits for
        // the reconnect backoff (500 ms), which is when the cancellation arrives.
        client.connector.record_leased("", b"v", None);

        let token = CancellationToken::new();
        let restore = spawn_restore(&client, 60, &token);
        tokio::time::sleep(Duration::from_millis(300)).await;
        token.cancel();
        let restored = tokio::time::timeout(Duration::from_secs(30), restore).await;

        let left_behind = lease_exists(&client).await;
        lose_lease(&client).await;
        assert!(matches!(restored, Ok(Ok(Ok(false)))), "{restored:?}");
        assert!(!left_behind, "the cancelled restore left its lease behind");
    }

    /// A write and a delete of one key that overlap leave the record as etcd ended up,
    /// whichever of the two it applied first.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn overlapping_write_and_delete_leave_the_record_as_etcd_ended_up() {
        const KEYS: usize = 500;
        let client = client_with_unattended_lease(60).await;
        let prefix = unique_prefix();
        let keys: Vec<String> = (0..KEYS).map(|i| format!("{prefix}{i:05}")).collect();
        for (i, key) in keys.iter().enumerate() {
            client.kv_put(key, b"v1", None).await.unwrap();
            // The one polled first is sent first.
            if i % 2 == 0 {
                let (put, delete) = tokio::join!(
                    client.kv_put(key, b"v2", None),
                    client.kv_delete(key.as_str(), None)
                );
                put.unwrap();
                delete.unwrap();
            } else {
                let (delete, put) = tokio::join!(
                    client.kv_delete(key.as_str(), None),
                    client.kv_put(key, b"v2", None)
                );
                delete.unwrap();
                put.unwrap();
            }
        }

        let in_etcd: HashMap<String, Vec<u8>> = client
            .kv_get_prefix(&prefix)
            .await
            .unwrap()
            .iter()
            .map(|kv| (kv.key_str().unwrap().to_string(), kv.value().to_vec()))
            .collect();
        let recorded: HashMap<String, Vec<u8>> = client
            .connector
            .leased_entries()
            .into_iter()
            .filter(|(key, _)| key.starts_with(&prefix))
            .collect();
        lose_lease(&client).await;
        println!(
            "{} of {KEYS} keys are in etcd, {} are recorded",
            in_etcd.len(),
            recorded.len()
        );
        let differing = keys
            .iter()
            .filter(|key| in_etcd.get(*key) != recorded.get(*key))
            .count();
        assert_eq!(
            differing, 0,
            "{differing} of {KEYS} keys are recorded differently from what etcd holds"
        );
    }

    /// A lease that expires while the keys are put back makes the next put fail with "not
    /// found", which is not a refusal (`only_a_refused_request_counts_as_a_refusal`): the
    /// next attempt grants the lease again. This pins the code etcd sends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_put_under_a_lost_lease_is_answered_with_not_found() {
        let client = client_with_unattended_lease(60).await;
        let key = format!("{}key", unique_prefix());
        lose_lease(&client).await;

        let options = PutOptions::new().with_lease(client.lease_id() as i64);
        let error = client
            .connector
            .kv_client()
            .put(key, "v", Some(options))
            .await
            .unwrap_err();
        println!("put under a lost lease: {error}");
        assert!(
            matches!(&error, etcd_client::Error::GRpcStatus(status) if status.code() == tonic::Code::NotFound),
            "{error}"
        );
    }

    /// The resumed restore recognises a lease that an earlier attempt granted by the message
    /// etcd sends; this pins that message.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn restore_resumes_on_a_lease_that_already_exists() {
        let client = client_with_unattended_lease(60).await;
        let prefix = unique_prefix();
        let key = format!("{prefix}key");
        client.kv_put(&key, b"v", None).await.unwrap();

        let options = LeaseGrantOptions::new().with_id(client.lease_id() as i64);
        let error = client
            .connector
            .get_client()
            .lease_client()
            .grant(60, Some(options))
            .await
            .unwrap_err();
        println!("second grant of a live lease id: {error}");
        assert!(
            error.to_string().contains("lease already exists"),
            "{error}"
        );

        let restored = tokio::time::timeout(
            Duration::from_secs(30),
            restore_lease(
                &client.connector,
                client.lease_id(),
                60,
                &CancellationToken::new(),
            ),
        )
        .await;
        let count = key_count(&client, &prefix).await;
        lose_lease(&client).await;
        assert!(matches!(restored, Ok(Ok(true))), "{restored:?}");
        assert_eq!(count, 1);
    }
}
