//! Codex-style permission gate: four modes plus an async multi-client
//! approval broker with first-responder-wins resolution.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use shared::{AgentEvent, ApprovalDecision, PendingApproval, PermissionMode};
use tokio::sync::{broadcast, oneshot};

use crate::types::AgentError;

/// Hard denylist of catastrophic shell commands, blocked in every mode.
const CATASTROPHIC_PATTERNS: &[&str] = &[
    "rm -rf /",
    "rm -fr /",
    "format c:",
    "mkfs",
    "shutdown",
    "del /s /q c:\\",
    "del /f /s /q c:\\",
];

/// True when a command string matches a catastrophic denylist pattern.
pub fn is_catastrophic(command: &str) -> bool {
    let lowered = command.to_lowercase();
    CATASTROPHIC_PATTERNS
        .iter()
        .any(|pattern| lowered.contains(pattern))
}

struct PendingEntry {
    approval: PendingApproval,
    responder: oneshot::Sender<(ApprovalDecision, String)>,
}

struct GateState {
    mode: PermissionMode,
    session_approved: HashSet<String>,
    pending: HashMap<String, PendingEntry>,
    next_id: u64,
}

/// Policy engine and approval broker. Share behind an `Arc`.
pub struct PermissionGate {
    events: broadcast::Sender<AgentEvent>,
    state: Mutex<GateState>,
}

impl PermissionGate {
    pub fn new(events: broadcast::Sender<AgentEvent>) -> Self {
        Self {
            events,
            state: Mutex::new(GateState {
                mode: PermissionMode::Ask,
                session_approved: HashSet::new(),
                pending: HashMap::new(),
                next_id: 0,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn set_mode(&self, mode: PermissionMode) {
        self.lock().mode = mode;
    }

    pub fn mode(&self) -> PermissionMode {
        self.lock().mode
    }

    /// Decide whether a tool call may run.
    ///
    /// Read-only tools are always allowed. Mutating tools follow the active
    /// permission mode; when approval is required this registers a pending
    /// request, broadcasts `ApprovalRequest` and awaits the first client
    /// decision. Returns `Ok(true)` when approved, `Ok(false)` when denied,
    /// and `Err` for policy denials (read-only mode, catastrophic commands).
    #[allow(clippy::too_many_arguments)]
    pub async fn check_or_request(
        &self,
        tool_name: &str,
        is_mutating: bool,
        is_file_edit: bool,
        summary: &str,
        details: &str,
        diff: Option<String>,
        events: &broadcast::Sender<AgentEvent>,
    ) -> Result<bool, AgentError> {
        if is_catastrophic(details) || is_catastrophic(summary) {
            return Err(AgentError::Tool(
                "blocked catastrophic command".to_string(),
            ));
        }
        if !is_mutating {
            return Ok(true);
        }
        if self.mode() == PermissionMode::ReadOnly {
            return Err(AgentError::Tool(format!(
                "{tool_name} is denied in read-only mode"
            )));
        }
        if self.lock().session_approved.contains(tool_name) {
            return Ok(true);
        }
        match self.mode() {
            PermissionMode::FullAuto => Ok(true),
            PermissionMode::AutoEdit if is_file_edit => Ok(true),
            _ => self
                .request_approval(tool_name, summary, details, diff, events)
                .await,
        }
    }

    async fn request_approval(
        &self,
        tool_name: &str,
        summary: &str,
        details: &str,
        diff: Option<String>,
        events: &broadcast::Sender<AgentEvent>,
    ) -> Result<bool, AgentError> {
        let (responder, receiver) = oneshot::channel();
        let request_id = {
            let mut state = self.lock();
            state.next_id += 1;
            let id = format!("req-{}", state.next_id);
            state.pending.insert(
                id.clone(),
                PendingEntry {
                    approval: PendingApproval {
                        request_id: id.clone(),
                        tool_name: tool_name.to_string(),
                        summary: summary.to_string(),
                        details: details.to_string(),
                        diff: diff.clone(),
                    },
                    responder,
                },
            );
            id
        };
        let _ = events.send(AgentEvent::ApprovalRequest {
            request_id: request_id.clone(),
            tool_name: tool_name.to_string(),
            summary: summary.to_string(),
            details: details.to_string(),
            diff,
        });
        let (decision, _decided_by) = receiver
            .await
            .map_err(|_| AgentError::ApprovalTimeout)?;
        Ok(decision != ApprovalDecision::Deny)
    }

    /// Dismiss all pending approvals (e.g. when the active turn is cancelled),
    /// broadcasting `ApprovalResolved` so every connected UI clears its prompt.
    pub fn cancel_all_pending(&self, reason: &str) {
        let entries: Vec<(String, PendingEntry)> = {
            let mut state = self.lock();
            state.pending.drain().collect()
        };
        for (request_id, entry) in entries {
            let _ = entry.responder.send((ApprovalDecision::Deny, reason.to_string()));
            let _ = self.events.send(AgentEvent::ApprovalResolved {
                request_id,
                decision: ApprovalDecision::Deny,
                decided_by: reason.to_string(),
            });
        }
    }

    /// Resolve a pending approval. First responder wins; later calls for the
    /// same request return `false`. Broadcasts `ApprovalResolved` so every
    /// client clears the prompt immediately.
    pub fn resolve(&self, request_id: &str, decision: ApprovalDecision, decided_by: &str) -> bool {
        let entry = match self.lock().pending.remove(request_id) {
            Some(entry) => entry,
            None => return false,
        };
        if decision == ApprovalDecision::ApproveForSession {
            self.lock()
                .session_approved
                .insert(entry.approval.tool_name.clone());
        }
        let _ = entry.responder.send((decision, decided_by.to_string()));
        let _ = self.events.send(AgentEvent::ApprovalResolved {
            request_id: request_id.to_string(),
            decision,
            decided_by: decided_by.to_string(),
        });
        true
    }

    /// Currently pending approvals, sorted by request id.
    pub fn pending_list(&self) -> Vec<PendingApproval> {
        let mut list: Vec<PendingApproval> = self
            .lock()
            .pending
            .values()
            .map(|entry| entry.approval.clone())
            .collect();
        list.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        list
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn gate() -> (Arc<PermissionGate>, broadcast::Receiver<AgentEvent>) {
        let (tx, rx) = broadcast::channel(64);
        (Arc::new(PermissionGate::new(tx)), rx)
    }

    fn events_of(_gate: &PermissionGate) -> broadcast::Sender<AgentEvent> {
        // Re-create a sender on the same channel is not possible; tests that
        // need to pass events use the channel sender directly.
        let (tx, _rx) = broadcast::channel(64);
        tx
    }

    /// Spawn a check_or_request call and wait until it registers a pending
    /// approval, returning its request id.
    async fn spawn_awaiting_approval(
        gate: Arc<PermissionGate>,
        tx: broadcast::Sender<AgentEvent>,
        tool_name: &str,
        is_file_edit: bool,
    ) -> tokio::task::JoinHandle<Result<bool, AgentError>> {
        let tool_name = tool_name.to_string();
        tokio::spawn(async move {
            gate.check_or_request(
                &tool_name,
                true,
                is_file_edit,
                "test summary",
                "test details",
                None,
                &tx,
            )
            .await
        })
    }

    async fn wait_for_pending(gate: &PermissionGate) -> String {
        for _ in 0..200 {
            let list = gate.pending_list();
            if let Some(first) = list.first() {
                return first.request_id.clone();
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("no pending approval registered");
    }

    #[tokio::test]
    async fn read_only_mode_allows_reads_and_denies_writes() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::ReadOnly);

        assert!(gate
            .check_or_request("read_file", false, false, "s", "d", None, &tx)
            .await
            .expect("read allowed"));

        let err = gate
            .check_or_request("write_file", true, true, "s", "d", None, &tx)
            .await
            .expect_err("write denied in read-only");
        assert!(matches!(err, AgentError::Tool(_)));
    }

    #[tokio::test]
    async fn ask_mode_auto_approves_reads_and_asks_for_writes() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::Ask);

        assert!(gate
            .check_or_request("search_files", false, false, "s", "d", None, &tx)
            .await
            .expect("read allowed"));

        let handle = spawn_awaiting_approval(gate.clone(), tx.clone(), "write_file", true).await;
        let request_id = wait_for_pending(&gate).await;
        assert!(gate.resolve(&request_id, ApprovalDecision::ApproveOnce, "web"));
        assert!(handle.await.expect("join").expect("approved"));
    }

    #[tokio::test]
    async fn deny_decision_blocks_the_call() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::Ask);

        let handle = spawn_awaiting_approval(gate.clone(), tx.clone(), "run_shell", false).await;
        let request_id = wait_for_pending(&gate).await;
        assert!(gate.resolve(&request_id, ApprovalDecision::Deny, "mobile"));
        assert!(!handle.await.expect("join").expect("resolved"));
    }

    #[tokio::test]
    async fn approve_for_session_skips_future_prompts() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::Ask);

        let handle = spawn_awaiting_approval(gate.clone(), tx.clone(), "run_shell", false).await;
        let request_id = wait_for_pending(&gate).await;
        assert!(gate.resolve(
            &request_id,
            ApprovalDecision::ApproveForSession,
            "web"
        ));
        assert!(handle.await.expect("join").expect("approved"));

        // Second call with the same tool is auto-approved without a prompt.
        assert!(gate
            .check_or_request("run_shell", true, false, "s", "d", None, &tx)
            .await
            .expect("session-approved"));
        assert!(gate.pending_list().is_empty());
    }

    #[tokio::test]
    async fn auto_edit_mode_approves_file_edits_but_asks_for_shell() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::AutoEdit);

        assert!(gate
            .check_or_request("edit_file", true, true, "s", "d", None, &tx)
            .await
            .expect("file edit auto-approved"));

        let handle = spawn_awaiting_approval(gate.clone(), tx.clone(), "run_shell", false).await;
        let request_id = wait_for_pending(&gate).await;
        assert!(gate.resolve(&request_id, ApprovalDecision::ApproveOnce, "web"));
        assert!(handle.await.expect("join").expect("approved"));
    }

    #[tokio::test]
    async fn full_auto_mode_approves_everything() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::FullAuto);

        for tool in ["write_file", "edit_file", "run_shell"] {
            assert!(gate
                .check_or_request(tool, true, tool != "run_shell", "s", "d", None, &tx)
                .await
                .expect("auto-approved"));
        }
        assert!(gate.pending_list().is_empty());
    }

    #[tokio::test]
    async fn catastrophic_commands_are_blocked_in_every_mode() {
        for mode in [
            PermissionMode::ReadOnly,
            PermissionMode::Ask,
            PermissionMode::AutoEdit,
            PermissionMode::FullAuto,
        ] {
            let (gate, _rx) = gate();
            let tx = events_of(&gate);
            gate.set_mode(mode);
            for command in [
                "rm -rf / --no-preserve-root",
                "format c:",
                "sudo mkfs.ext4 /dev/sda",
                "shutdown now",
                "del /s /q c:\\windows",
            ] {
                let err = gate
                    .check_or_request("run_shell", true, false, "s", command, None, &tx)
                    .await
                    .expect_err("catastrophic command blocked");
                assert!(matches!(err, AgentError::Tool(_)), "blocked: {command}");
            }
        }
        assert!(is_catastrophic("rm -rf /"));
        assert!(!is_catastrophic("rm -rf build/"));
    }

    #[tokio::test]
    async fn concurrent_resolve_first_decision_wins() {
        let (gate, _rx) = gate();
        let tx = events_of(&gate);
        gate.set_mode(PermissionMode::Ask);

        let handle = spawn_awaiting_approval(gate.clone(), tx.clone(), "write_file", true).await;
        let request_id = wait_for_pending(&gate).await;

        let first = {
            let gate = gate.clone();
            let id = request_id.clone();
            tokio::spawn(async move { gate.resolve(&id, ApprovalDecision::ApproveOnce, "web") })
        };
        let second = {
            let gate = gate.clone();
            let id = request_id.clone();
            tokio::spawn(async move { gate.resolve(&id, ApprovalDecision::Deny, "mobile") })
        };
        let (first_won, second_won) = (
            first.await.expect("first task"),
            second.await.expect("second task"),
        );
        assert!(first_won ^ second_won, "exactly one responder wins");

        // The pending call resolves with the winner's decision.
        let approved = handle.await.expect("join").expect("resolved");
        assert_eq!(approved, first_won);
        assert!(gate.pending_list().is_empty());
    }

    #[tokio::test]
    async fn resolve_broadcasts_approval_resolved() {
        let (tx, mut rx) = broadcast::channel(64);
        let gate = Arc::new(PermissionGate::new(tx.clone()));
        gate.set_mode(PermissionMode::Ask);

        let handle = spawn_awaiting_approval(gate.clone(), tx.clone(), "write_file", true).await;
        let request_id = wait_for_pending(&gate).await;
        assert!(gate.resolve(&request_id, ApprovalDecision::ApproveOnce, "web"));
        handle.await.expect("join").expect("approved");

        let mut saw_request = false;
        let mut saw_resolved = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::ApprovalRequest { request_id: id, .. } if id == request_id => {
                    saw_request = true
                }
                AgentEvent::ApprovalResolved {
                    request_id: id,
                    decision,
                    ..
                } if id == request_id => {
                    saw_resolved = true;
                    assert_eq!(decision, ApprovalDecision::ApproveOnce);
                }
                _ => {}
            }
        }
        assert!(saw_request && saw_resolved);
    }
}