//! Uzun süren ve etkileşimli süreçler: `exec_command` + `write_stdin`.
//!
//! `exec_command` komutu başlatır ve en fazla `yield_time_ms` kadar bekler.
//! Komut o sürede biterse çıkış kodu döner; bitmezse süreç arka planda bir
//! oturum olarak yaşamaya devam eder ve model `write_stdin` ile ona girdi
//! yazabilir veya yalnızca yeni çıktıyı okuyabilir (dev sunucusu, REPL,
//! soru soran kurulum betikleri). Oturumlar ajan kapanınca öldürülür.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use shared::{AgentEvent, OutputStream};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

use super::shell::build_command;
use super::{resolve_workspace_path, truncate_middle, Tool, ToolContext};
use crate::types::{AgentError, ToolOutcome};

/// Aynı anda yaşayabilecek en fazla oturum.
const MAX_SESSIONS: usize = 64;
/// Okunmamış çıktı tamponu; aşılırsa en eski kısım atılır.
const BUFFER_CAP: usize = 1024 * 1024;
const MIN_YIELD_MS: u64 = 250;
const MAX_YIELD_MS: u64 = 30_000;
const DEFAULT_EXEC_YIELD_MS: u64 = 10_000;
const DEFAULT_POLL_YIELD_MS: u64 = 5_000;
const MAX_POLL_YIELD_MS: u64 = 300_000;
const DEFAULT_MAX_TOKENS: usize = 10_000;

struct Session {
    command: String,
    started: Instant,
    child: tokio::sync::Mutex<tokio::process::Child>,
    stdin: tokio::sync::Mutex<Option<tokio::process::ChildStdin>>,
    /// Henüz modele verilmemiş çıktı.
    unread: Mutex<String>,
    dropped: Mutex<usize>,
    changed: tokio::sync::Notify,
    exit: Mutex<Option<Option<i32>>>,
}

impl Session {
    fn push(&self, chunk: &str) {
        let mut buf = self.unread.lock().unwrap_or_else(|e| e.into_inner());
        buf.push_str(chunk);
        if buf.len() > BUFFER_CAP {
            let mut cut = buf.len() - BUFFER_CAP;
            while !buf.is_char_boundary(cut) {
                cut += 1;
            }
            buf.drain(..cut);
            *self.dropped.lock().unwrap_or_else(|e| e.into_inner()) += cut;
        }
        drop(buf);
        self.changed.notify_waiters();
    }

    fn take_unread(&self) -> String {
        let mut text = std::mem::take(&mut *self.unread.lock().unwrap_or_else(|e| e.into_inner()));
        let dropped = std::mem::take(&mut *self.dropped.lock().unwrap_or_else(|e| e.into_inner()));
        if dropped > 0 {
            text.insert_str(0, &format!("[{dropped} bytes of older output were dropped]\n"));
        }
        text
    }

    fn exit_code(&self) -> Option<Option<i32>> {
        *self.exit.lock().unwrap_or_else(|e| e.into_inner())
    }
}

type Registry = Mutex<HashMap<u32, Arc<Session>>>;

fn registry() -> &'static Registry {
    static SESSIONS: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
    SESSIONS.get_or_init(Default::default)
}

fn next_id() -> u32 {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// `/ps` için: (kimlik, komut, çalışıyor mu, geçen saniye).
pub fn list_sessions() -> Vec<(u32, String, bool, u64)> {
    let map = registry().lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<_> = map
        .iter()
        .map(|(id, s)| (*id, s.command.clone(), s.exit_code().is_none(), s.started.elapsed().as_secs()))
        .collect();
    out.sort_by_key(|s| s.0);
    out
}

/// Tüm arka plan süreçlerini öldürür (`/stop` ve kapanış). Öldürülen sayıyı döner.
pub async fn stop_all() -> usize {
    let sessions: Vec<Arc<Session>> = registry().lock().unwrap_or_else(|e| e.into_inner()).drain().map(|(_, s)| s).collect();
    let mut killed = 0;
    for s in sessions {
        if s.exit_code().is_none() {
            let _ = s.child.lock().await.start_kill();
            killed += 1;
        }
    }
    killed
}

/// Kapasite dolduysa önce bitmiş, sonra en eski oturumu çıkarır.
async fn make_room() {
    let victim = {
        let map = registry().lock().unwrap_or_else(|e| e.into_inner());
        if map.len() < MAX_SESSIONS {
            return;
        }
        map.iter()
            .min_by_key(|(id, s)| (s.exit_code().is_none(), **id))
            .map(|(id, s)| (*id, s.clone()))
    };
    if let Some((id, s)) = victim {
        let _ = s.child.lock().await.start_kill();
        registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }
}

async fn pump(pipe: Option<impl AsyncRead + Unpin>, session: Arc<Session>) {
    let Some(mut pipe) = pipe else { return };
    let mut buf = [0u8; 8192];
    let mut carry = 0usize;
    loop {
        let n = match pipe.read(&mut buf[carry..]).await {
            Ok(n) => n,
            Err(_) => return,
        };
        let len = carry + n;
        let mut end = len;
        if n > 0 {
            if let Err(e) = std::str::from_utf8(&buf[..len]) {
                if e.error_len().is_none() {
                    end = e.valid_up_to();
                }
            }
        }
        if end > 0 {
            session.push(&String::from_utf8_lossy(&buf[..end]));
        }
        if n == 0 {
            return;
        }
        buf.copy_within(end..len, 0);
        carry = len - end;
    }
}

/// Oturumu süreç bitene, süre dolana veya iptal edilene kadar izler; bu arada
/// gelen çıktıyı canlı olarak yayınlar. Dönüş: toplanan çıktı.
async fn watch(session: &Arc<Session>, ctx: &ToolContext, wait: Duration) -> Result<String, AgentError> {
    let deadline = tokio::time::Instant::now() + wait;
    let mut cancel = ctx.cancel.clone();
    let mut collected = String::new();
    loop {
        let notified = session.changed.notified();
        let chunk = session.take_unread();
        if !chunk.is_empty() {
            let _ = ctx.events.send(AgentEvent::ToolOutput {
                turn_id: ctx.turn_id.clone(),
                call_id: ctx.call_id.clone(),
                stream: OutputStream::Stdout,
                chunk: chunk.clone(),
            });
            collected.push_str(&chunk);
        }
        if session.exit_code().is_some() {
            return Ok(collected);
        }
        tokio::select! {
            () = notified => {}
            () = tokio::time::sleep_until(deadline) => {
                collected.push_str(&session.take_unread());
                return Ok(collected);
            }
            res = cancel.changed() => {
                if res.is_err() || *cancel.borrow() {
                    return Err(AgentError::Cancelled);
                }
            }
        }
    }
}

fn clamp_ms(args: &Value, default: u64, max: u64) -> Duration {
    let ms = args.get("yield_time_ms").and_then(Value::as_u64).unwrap_or(default).clamp(MIN_YIELD_MS, max);
    Duration::from_millis(ms)
}

/// Modele dönen sonuç: çıktı + durum satırı.
fn report(id: u32, session: &Arc<Session>, output: String, args: &Value) -> ToolOutcome {
    let max_tokens = args.get("max_output_tokens").and_then(Value::as_u64).map_or(DEFAULT_MAX_TOKENS, |v| v as usize);
    let body = truncate_middle(&output, max_tokens.saturating_mul(4).max(1000));
    let elapsed = session.started.elapsed().as_secs_f32();
    match session.exit_code() {
        Some(code) => {
            registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            let code_text = code.map_or("killed by signal".to_string(), |c| format!("exit code {c}"));
            ToolOutcome {
                ok: code == Some(0),
                summary: format!("{code_text} after {elapsed:.1}s"),
                output: format!("{body}\n[process exited: {code_text}, wall time {elapsed:.1}s]"),
                diff: None,
            }
        }
        None => ToolOutcome {
            ok: true,
            summary: format!("running in background (session {id})"),
            output: format!(
                "{body}\n[process still running after {elapsed:.1}s; session_id={id}. \
                 Call write_stdin with this session_id to send input, poll for more output, or kill it]"
            ),
            diff: None,
        },
    }
}

// ---------------------------------------------------------------------------
// exec_command
// ---------------------------------------------------------------------------

pub struct ExecCommand;

impl Tool for ExecCommand {
    fn name(&self) -> &str {
        "exec_command"
    }

    fn description(&self) -> &str {
        "Start a command and wait up to yield_time_ms for it. If it finishes you get its output and exit code; \
         otherwise it keeps running in the background and you get a session_id for write_stdin. \
         Use this for dev servers, watchers, REPLs and commands that ask questions. \
         For ordinary short commands run_shell is simpler."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "cmd": { "type": "string", "description": "Shell command line." },
                "workdir": { "type": "string", "description": "Working directory relative to workspace." },
                "yield_time_ms": { "type": "integer", "description": "How long to wait before returning (250-30000, default 10000)." },
                "max_output_tokens": { "type": "integer", "description": "Output budget (default 10000 tokens)." },
            },
            "required": ["cmd"],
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
            let cmd_text = args
                .get("cmd")
                .or_else(|| args.get("command"))
                .and_then(Value::as_str)
                .filter(|c| !c.trim().is_empty())
                .ok_or_else(|| AgentError::Tool("missing 'cmd' argument".into()))?;
            let mut cmd = build_command(cmd_text);
            cmd.current_dir(&ctx.workspace);
            if let Some(dir) = args.get("workdir").and_then(Value::as_str).filter(|d| !d.trim().is_empty()) {
                cmd.current_dir(resolve_workspace_path(&ctx.workspace, dir)?);
            }
            cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
            make_room().await;
            let mut child = cmd.spawn()?;
            let (stdout, stderr, stdin) = (child.stdout.take(), child.stderr.take(), child.stdin.take());
            let session = Arc::new(Session {
                command: cmd_text.to_string(),
                started: Instant::now(),
                child: tokio::sync::Mutex::new(child),
                stdin: tokio::sync::Mutex::new(stdin),
                unread: Mutex::new(String::new()),
                dropped: Mutex::new(0),
                changed: tokio::sync::Notify::new(),
                exit: Mutex::new(None),
            });
            let id = next_id();
            registry().lock().unwrap_or_else(|e| e.into_inner()).insert(id, session.clone());

            // Okuyucular ve çıkışı bekleyen görev süreç yaşadıkça çalışır.
            let (out_task, err_task) = (tokio::spawn(pump(stdout, session.clone())), tokio::spawn(pump(stderr, session.clone())));
            let waiter = session.clone();
            tokio::spawn(async move {
                let _ = out_task.await;
                let _ = err_task.await;
                let status = loop {
                    if let Ok(Some(status)) = waiter.child.lock().await.try_wait() {
                        break status;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                };
                *waiter.exit.lock().unwrap_or_else(|e| e.into_inner()) = Some(status.code());
                waiter.changed.notify_waiters();
            });

            let output = match watch(&session, &ctx, clamp_ms(&args, DEFAULT_EXEC_YIELD_MS, MAX_YIELD_MS)).await {
                Ok(out) => out,
                Err(e) => {
                    let _ = session.child.lock().await.start_kill();
                    registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                    return Err(e);
                }
            };
            Ok(report(id, &session, output, &args))
        })
    }
}

// ---------------------------------------------------------------------------
// write_stdin
// ---------------------------------------------------------------------------

pub struct WriteStdin;

impl Tool for WriteStdin {
    fn name(&self) -> &str {
        "write_stdin"
    }

    fn description(&self) -> &str {
        "Interact with a background process started by exec_command: write characters to its stdin \
         (include \\n to press Enter), or send empty chars to just wait for new output. Set kill=true to stop it."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "session_id": { "type": "integer" },
                "chars": { "type": "string", "description": "Text to write; empty polls for output." },
                "kill": { "type": "boolean", "description": "Terminate the process." },
                "yield_time_ms": { "type": "integer", "description": "Wait time (writes default 250 ms, polls default 5000 ms, max 300000)." },
                "max_output_tokens": { "type": "integer" },
            },
            "required": ["session_id"],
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
            let id = args.get("session_id").and_then(Value::as_u64).unwrap_or(0) as u32;
            let session = registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&id)
                .cloned()
                .ok_or_else(|| AgentError::Tool(format!("no running session {id}; it may have exited already")))?;
            if args.get("kill").and_then(Value::as_bool).unwrap_or(false) {
                let _ = session.child.lock().await.start_kill();
                let output = watch(&session, &ctx, Duration::from_secs(3)).await.unwrap_or_default();
                registry().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
                return Ok(ToolOutcome {
                    ok: true,
                    summary: format!("killed session {id}"),
                    output: format!("{}\n[session {id} killed]", truncate_middle(&output, 8000)),
                    diff: None,
                });
            }
            let chars = args.get("chars").and_then(Value::as_str).unwrap_or("");
            let wait = if chars.is_empty() {
                clamp_ms(&args, DEFAULT_POLL_YIELD_MS, MAX_POLL_YIELD_MS)
            } else {
                let mut stdin = session.stdin.lock().await;
                let pipe = stdin.as_mut().ok_or_else(|| AgentError::Tool("stdin is closed".into()))?;
                pipe.write_all(chars.as_bytes()).await?;
                pipe.flush().await?;
                clamp_ms(&args, MIN_YIELD_MS, MAX_YIELD_MS)
            };
            let output = watch(&session, &ctx, wait).await?;
            Ok(report(id, &session, output, &args))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::test_context;

    fn ws() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("aumory-proc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn short_command_returns_exit_code() {
        let dir = ws();
        let out = ExecCommand.execute(json!({"cmd": "echo quick-done"}), test_context(&dir).0).await.unwrap();
        assert!(out.output.contains("quick-done") && out.output.contains("exit code 0"), "{}", out.output);
    }

    #[tokio::test]
    async fn interactive_session_reads_stdin_and_can_be_killed() {
        let dir = ws();
        let script = if cfg!(windows) {
            "$l = [Console]::In.ReadLine(); Write-Output \"got:$l\"; Start-Sleep -Seconds 60"
        } else {
            "read l; echo \"got:$l\"; sleep 60"
        };
        let started = ExecCommand
            .execute(json!({"cmd": script, "yield_time_ms": 1500}), test_context(&dir).0)
            .await
            .unwrap();
        assert!(started.output.contains("session_id="), "{}", started.output);
        let id: u64 = started.output.split("session_id=").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
        let reply = WriteStdin
            .execute(json!({"session_id": id, "chars": "hello\n", "yield_time_ms": 5000}), test_context(&dir).0)
            .await
            .unwrap();
        assert!(reply.output.contains("got:hello"), "{}", reply.output);
        let killed = WriteStdin.execute(json!({"session_id": id, "kill": true}), test_context(&dir).0).await.unwrap();
        assert!(killed.summary.contains("killed"));
        assert!(WriteStdin.execute(json!({"session_id": id}), test_context(&dir).0).await.is_err());
    }
}
