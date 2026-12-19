//! Streaming shell execution: run_shell with live output, timeout and cancel.

use std::future::Future;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use serde_json::{json, Value};
use shared::{AgentEvent, OutputStream};
use tokio::io::{AsyncRead, AsyncReadExt};

use super::{resolve_workspace_path, Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

/// Returned model-facing output is capped at 32 KiB (preserving head + tail so
/// final compiler errors and test failures are never lost).
const OUTPUT_CAP: usize = 32 * 1024;
/// Head portion kept when output exceeds `OUTPUT_CAP`.
const OUTPUT_HEAD_BYTES: usize = 4 * 1024;
/// Bounded rolling buffer cap so noisy processes never exhaust RAM.
const ROLLING_TAIL_CAP: usize = 28 * 1024;
const DEFAULT_TIMEOUT_SECS: u64 = 60;

/// Bounded output collector that preserves the head and rolling tail when output
/// exceeds `OUTPUT_CAP`, ensuring trailing errors/stacktraces stay intact (Pi-inspired).
#[derive(Default)]
struct BoundedOutput {
    head: String,
    tail: String,
    truncated_bytes: usize,
}

impl BoundedOutput {
    fn push(&mut self, chunk: &str) {
        if self.truncated_bytes == 0 && self.head.len() + chunk.len() <= OUTPUT_CAP {
            self.head.push_str(chunk);
            return;
        }
        if self.truncated_bytes == 0 {
            // Transition into head + rolling tail mode on first overflow.
            let split = floor_char_boundary(&self.head, OUTPUT_HEAD_BYTES.min(self.head.len()));
            let overflow = self.head.split_off(split);
            self.append_tail(&overflow);
        }
        self.append_tail(chunk);
    }

    fn append_tail(&mut self, chunk: &str) {
        self.tail.push_str(chunk);
        if self.tail.len() > ROLLING_TAIL_CAP {
            let excess = self.tail.len() - ROLLING_TAIL_CAP;
            let cut = ceil_char_boundary(&self.tail, excess);
            self.tail.drain(..cut);
            self.truncated_bytes = self.truncated_bytes.saturating_add(cut);
        } else if self.truncated_bytes == 0 {
            self.truncated_bytes = 1; // mark truncated state if overflow just began
        }
    }

    fn into_string(self) -> String {
        if self.truncated_bytes == 0 {
            return self.head;
        }
        format!(
            "{}\n\n... [middle output truncated (~{} bytes omitted); showing final {} bytes] ...\n\n{}",
            self.head.trim_end(),
            self.truncated_bytes,
            self.tail.len(),
            self.tail.trim_start()
        )
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

pub struct RunShell;

/// Wrap a command for Windows PowerShell 5.1: UTF-8 output (the console code
/// page mangles non-ASCII text), and an exit code that follows the program that
/// ran. `2>&1` on a native program sets `$?` to false even when it exits 0, so
/// a native exit code wins; `$?` decides only when no native program ran.
#[cfg_attr(not(windows), allow(dead_code))]
fn powershell_script(command: &str) -> String {
    format!(
        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); $OutputEncoding = [Console]::OutputEncoding\n\
         $global:LASTEXITCODE = $null\n\
         {command}\n\
         $__ok = $?\n\
         if ($null -ne $global:LASTEXITCODE) {{ exit $global:LASTEXITCODE }}\n\
         if (-not $__ok) {{ exit 1 }}"
    )
}

pub(crate) fn build_command(command: &str) -> tokio::process::Command {
    #[cfg(windows)]
    {
        let mut cmd = tokio::process::Command::new("powershell.exe");
        cmd.args(["-NoProfile", "-NonInteractive", "-Command", &powershell_script(command)]);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = tokio::process::Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

impl Tool for RunShell {
    fn name(&self) -> &str {
        "run_shell"
    }

    fn description(&self) -> &str {
        "Run a shell command (powershell.exe on Windows, sh on Unix), \
         streaming stdout/stderr live. Supports cwd and timeout_secs."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command line to execute." },
                "cwd": { "type": "string", "description": "Working directory relative to workspace." },
                "timeout_secs": { "type": "integer", "description": "Kill the command after this many seconds (default: 60)." },
            },
            "required": ["command"],
        })
    }

    fn is_mutating(&self) -> bool {
        true
    }

    fn execute<'a>(
        &'a self,
        args: Value,
        ctx: ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutcome, AgentError>> + Send + 'a>> {
        Box::pin(async move {
            let command = args
                .get("command")
                .and_then(Value::as_str)
                .ok_or_else(|| AgentError::Tool("missing 'command' argument".into()))?;
            let timeout_secs = args
                .get("timeout_secs")
                .and_then(Value::as_u64)
                .filter(|s| *s > 0)
                .unwrap_or(DEFAULT_TIMEOUT_SECS);

            let mut cmd = build_command(command);
            cmd.current_dir(&ctx.workspace);
            if let Some(cwd) = args.get("cwd").and_then(Value::as_str) {
                cmd.current_dir(resolve_workspace_path(&ctx.workspace, cwd)?);
            }
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
            let mut child = cmd.spawn()?;

            // Take the pipes out so the drain future does not borrow `child`
            // and the timeout/cancel branches can still kill and reap it.
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let collected = std::sync::Mutex::new(BoundedOutput::default());

            let drain = async {
                tokio::try_join!(
                    drain_pipe(stdout, &ctx, OutputStream::Stdout, &collected),
                    drain_pipe(stderr, &ctx, OutputStream::Stderr, &collected),
                )?;
                child.wait().await
            };

            let mut cancel_rx = ctx.cancel.clone();
            let timeout = tokio::time::sleep(Duration::from_secs(timeout_secs));
            tokio::pin!(timeout);

            enum Stop {
                Finished(std::process::ExitStatus),
                TimedOut,
                Cancelled,
            }

            let stop = tokio::select! {
                status = drain => Stop::Finished(status?),
                () = &mut timeout => {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    Stop::TimedOut
                }
                () = wait_for_cancel(&mut cancel_rx) => {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    Stop::Cancelled
                }
            };

            let output = collected
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .into_string();
            match stop {
                Stop::Cancelled => Err(AgentError::Cancelled),
                Stop::TimedOut => Ok(ToolOutcome {
                    ok: false,
                    summary: format!("command timed out after {timeout_secs}s"),
                    output,
                    diff: None,
                }),
                Stop::Finished(status) => {
                    let ok = status.success();
                    Ok(ToolOutcome {
                        ok,
                        summary: match status.code() {
                            Some(code) => format!("exit code {code}"),
                            None => "terminated by signal".to_string(),
                        },
                        output,
                        diff: None,
                    })
                }
            }
        })
    }
}

/// Resolve when the cancel watch flips to `true`. A dropped sender means
/// the session ended, which is also treated as cancellation.
async fn wait_for_cancel(cancel_rx: &mut tokio::sync::watch::Receiver<bool>) {
    loop {
        match cancel_rx.changed().await {
            Ok(()) => {
                if *cancel_rx.borrow() {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

/// Stream partial lines immediately. Keep incomplete UTF-8 sequences for the next read.
async fn drain_pipe(
    pipe: Option<impl AsyncRead + Unpin>, ctx: &ToolContext, stream: OutputStream,
    collected: &std::sync::Mutex<BoundedOutput>,
) -> std::io::Result<()> {
    let Some(mut pipe) = pipe else { return Ok(()) };
    let mut buf = [0u8; 8192];
    let mut carry = 0;
    loop {
        let n = pipe.read(&mut buf[carry..]).await?;
        let len = carry + n;
        let mut end = len;
        if n > 0 {
            if let Err(e) = std::str::from_utf8(&buf[..len]) {
                if e.error_len().is_none() { end = e.valid_up_to(); }
            }
        }
        if end > 0 { emit(ctx, stream, &String::from_utf8_lossy(&buf[..end]), collected); }
        if n == 0 { return Ok(()); }
        buf.copy_within(end..len, 0);
        carry = len - end;
    }
}

/// Preserve the exact bytes represented by each text chunk.
fn emit(ctx: &ToolContext, stream: OutputStream, chunk: &str, collected: &std::sync::Mutex<BoundedOutput>) {
    let _ = ctx.events.send(AgentEvent::ToolOutput {
        turn_id: ctx.turn_id.clone(),
        call_id: ctx.call_id.clone(),
        stream,
        chunk: chunk.to_string(),
    });
    let mut guard = collected.lock().unwrap_or_else(|e| e.into_inner());
    guard.push(chunk);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::test_context;
    use serde_json::json;

    fn temp_workspace(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "codeagent-shell-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp workspace");
        dir
    }

    #[tokio::test]
    async fn echo_streams_output_and_succeeds() {
        let ws = temp_workspace("echo");
        let (ctx, _cancel_keep) = test_context(&ws);
        let (tx, mut rx) = tokio::sync::broadcast::channel(64);
        let ctx = ToolContext {
            events: tx.clone(),
            ..ctx
        };

        let outcome = RunShell
            .execute(json!({"command": "echo hello-from-shell"}), ctx)
            .await
            .expect("run ok");
        assert!(outcome.ok);
        assert!(outcome.output.contains("hello-from-shell"));
        assert!(outcome.summary.contains("exit code 0"));

        // The same line must have been broadcast as a ToolOutput event.
        let mut saw_event = false;
        while let Ok(event) = rx.try_recv() {
            if let AgentEvent::ToolOutput {
                stream, chunk, ..
            } = event
            {
                if stream == OutputStream::Stdout && chunk.contains("hello-from-shell") {
                    saw_event = true;
                }
            }
        }
        assert!(saw_event, "expected streamed ToolOutput event");
    }

    #[tokio::test]
    async fn streams_before_newline_and_preserves_split_utf8() {
        use tokio::io::AsyncWriteExt;
        let (ctx, _cancel) = test_context(&std::env::temp_dir());
        let mut rx = ctx.events.subscribe();
        let (mut tx, pipe) = tokio::io::duplex(64);
        let collected = std::sync::Mutex::new(BoundedOutput::default());
        let writer = async {
            tx.write_all(b"start\xc3").await.unwrap();
            let event = tokio::time::timeout(Duration::from_secs(1), rx.recv()).await.unwrap().unwrap();
            assert!(matches!(event, AgentEvent::ToolOutput {chunk, ..} if chunk == "start"));
            tx.write_all(b"\xbc!").await.unwrap();
            tx.shutdown().await.unwrap();
        };
        let (_, result) = tokio::join!(writer, drain_pipe(Some(pipe), &ctx, OutputStream::Stdout, &collected));
        result.unwrap();
        assert_eq!(collected.into_inner().unwrap().into_string(), "start\u{fc}!");
    }

    #[test]
    fn bounded_output_keeps_head_and_trailing_errors() {
        let mut out = BoundedOutput::default();
        out.push("HEAD_MARKER\n");
        let filler = "x".repeat(4096);
        for _ in 0..16 {
            out.push(&filler);
            out.push("\n");
        }
        out.push("FATAL_TAIL_ERROR: assertion failed\n");
        let text = out.into_string();
        assert!(text.contains("HEAD_MARKER"), "must keep leading head context");
        assert!(text.contains("omitted"), "must insert middle omission marker");
        assert!(
            text.contains("FATAL_TAIL_ERROR: assertion failed"),
            "must preserve trailing compiler/test errors"
        );
        assert!(text.len() <= OUTPUT_CAP + 256);
    }

    #[tokio::test]
    async fn nonzero_exit_code_is_reported() {
        let ws = temp_workspace("exit");
        let (ctx, _cancel_tx) = test_context(&ws);
        let outcome = RunShell
            .execute(json!({"command": "exit 3"}), ctx)
            .await
            .expect("run completes even on failure");
        assert!(!outcome.ok);
        assert!(outcome.summary.contains('3'));
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn powershell_exit_codes_and_utf8_follow_the_program() {
        let ws = temp_workspace("psexit");
        let run = |command: &str| {
            let (ctx, cancel) = test_context(&ws);
            let fut = RunShell.execute(json!({ "command": command }), ctx);
            async move {
                let _keep = cancel;
                fut.await.expect("run completes")
            }
        };
        // Native stderr merged with 2>&1 is not a failure when the program exits 0.
        assert!(run("cmd /c \"echo warn 1>&2\" 2>&1").await.ok);
        assert!(!run("cmd /c exit 4").await.ok);
        assert!(!run("Get-Item C:\\definitely\\missing\\path").await.ok);
        let out = run("Write-Output 'çğışöü'").await;
        assert!(out.ok && out.output.contains("çğışöü"), "{}", out.output);
    }

    #[tokio::test]
    async fn timeout_kills_long_running_command() {
        let ws = temp_workspace("timeout");
        let (ctx, _cancel_tx) = test_context(&ws);
        let command = if cfg!(windows) {
            "Start-Sleep -Seconds 30"
        } else {
            "sleep 30"
        };
        let outcome = RunShell
            .execute(json!({"command": command, "timeout_secs": 1}), ctx)
            .await
            .expect("timeout returns an outcome, not an error");
        assert!(!outcome.ok);
        assert!(outcome.summary.contains("timed out"));
    }

    #[tokio::test]
    async fn cancel_stops_command() {
        let ws = temp_workspace("cancel");
        let (ctx, cancel_tx) = test_context(&ws);
        let command = if cfg!(windows) {
            "Start-Sleep -Seconds 30"
        } else {
            "sleep 30"
        };
        let cancel_tx2 = cancel_tx.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            let _ = cancel_tx2.send(true);
        });
        let err = RunShell
            .execute(json!({"command": command, "timeout_secs": 30}), ctx)
            .await
            .expect_err("cancelled run returns Cancelled");
        assert!(matches!(err, AgentError::Cancelled));
    }
}