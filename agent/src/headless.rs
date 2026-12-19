//! Etkileşimsiz çalışma: `aumory exec`.
//!
//! - İnsan modu: ilerleme stderr'e, son cevap stdout'a yazılır (borulara uygun).
//! - `--json`: her olay stdout'a bir JSON satırı olarak yazılır (JSONL).
//! - `--mode rpc`: stdin'den JSONL `ClientMessage` komutları okunur, tüm
//!   olaylar stdout'a JSONL olarak yazılır. Web/Android ile aynı protokoldür;
//!   SDK'lar ve editör eklentileri bunu kullanır.
//!
//! Kullanıcı olmadığı için onay isteyen araçlar otomatik reddedilir ve
//! modele başka yol bulması söylenir (RPC modunda onaylar dışarıya sorulur).

use std::io::{IsTerminal, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use shared::{AgentEvent, ApprovalDecision, ClientMessage, PermissionMode, ThinkingLevel};
use tokio::io::AsyncBufReadExt;
use tokio::sync::broadcast;

use crate::config::AppConfig;
use crate::engine::AgentEngine;

/// Çıkış kodları.
pub const EXIT_OK: i32 = 0;
pub const EXIT_AGENT_ERROR: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_TIMEOUT: i32 = 3;
pub const EXIT_CANCELLED: i32 = 130;

#[derive(Debug, Clone, clap::Args)]
pub struct ExecArgs {
    /// Görev. Verilmezse veya `-` ise stdin'den okunur; borudan gelen stdin
    /// ayrıca istemle birlikte <stdin> bloğu olarak eklenir.
    pub prompt: Option<String>,
    /// Çalışma klasörü.
    #[arg(long = "cd", short = 'C', default_value = ".")]
    pub workspace: PathBuf,
    /// Olayları JSONL olarak yaz.
    #[arg(long)]
    pub json: bool,
    /// `rpc`: stdin'den komut, stdout'a olay akışı (uzun ömürlü).
    #[arg(long, value_parser = ["rpc"])]
    pub mode: Option<String>,
    /// Son cevabı bu dosyaya da yaz.
    #[arg(long = "output-last-message", short = 'o')]
    pub output_last_message: Option<PathBuf>,
    /// Son cevabın uyması gereken JSON şeması dosyası.
    #[arg(long = "output-schema")]
    pub output_schema: Option<PathBuf>,
    /// İsteme eklenecek görseller.
    #[arg(long = "image", short = 'i')]
    pub images: Vec<PathBuf>,
    #[arg(long, short = 'm')]
    pub model: Option<String>,
    /// off, low, medium, high, xhigh
    #[arg(long)]
    pub effort: Option<String>,
    /// İzin modu: read_only (varsayılan), ask, auto_edit, full_auto.
    #[arg(long)]
    pub permission: Option<String>,
    /// Dosya düzenleme ve kabuk komutlarına izin ver (`--permission full_auto`).
    #[arg(long)]
    pub full_auto: bool,
    /// Son sohbete devam et (varsayılan: yeni sohbet).
    #[arg(long)]
    pub resume: bool,
    /// En fazla süre (saniye).
    #[arg(long)]
    pub timeout: Option<u64>,
    /// Sistem promptunun sonuna eklenecek metin.
    #[arg(long = "append-system-prompt")]
    pub append_system_prompt: Option<String>,
}

impl ExecArgs {
    /// `-p "görev"` kısa yolu için varsayılan ayarlar.
    pub fn from_prompt(prompt: String) -> Self {
        Self {
            prompt: Some(prompt),
            workspace: PathBuf::from("."),
            json: false,
            mode: None,
            output_last_message: None,
            output_schema: None,
            images: Vec::new(),
            model: None,
            effort: None,
            permission: None,
            full_auto: false,
            resume: false,
            timeout: None,
            append_system_prompt: None,
        }
    }
}

fn parse_effort(text: &str) -> Option<ThinkingLevel> {
    Some(match text {
        "off" | "none" => ThinkingLevel::Off,
        "low" | "minimal" => ThinkingLevel::Low,
        "medium" => ThinkingLevel::Medium,
        "high" => ThinkingLevel::High,
        "xhigh" | "max" => ThinkingLevel::Xhigh,
        _ => return None,
    })
}

pub fn parse_permission(text: &str) -> Option<PermissionMode> {
    Some(match text.replace('-', "_").as_str() {
        "read_only" | "readonly" => PermissionMode::ReadOnly,
        "ask" => PermissionMode::Ask,
        "auto_edit" => PermissionMode::AutoEdit,
        "full_auto" => PermissionMode::FullAuto,
        _ => return None,
    })
}

/// İstem metnini, borudan gelen stdin'i ve görsel işaretlerini birleştirir.
fn build_prompt(args: &ExecArgs) -> Result<String, String> {
    let piped = !std::io::stdin().is_terminal();
    let mut stdin_text = String::new();
    if piped && args.mode.is_none() {
        std::io::stdin().read_to_string(&mut stdin_text).map_err(|e| format!("cannot read stdin: {e}"))?;
    }
    let mut prompt = match args.prompt.as_deref() {
        None | Some("-") if !stdin_text.trim().is_empty() => std::mem::take(&mut stdin_text),
        None | Some("-") => return Err("no prompt given (pass it as an argument or pipe it on stdin)".into()),
        Some(p) => p.to_string(),
    };
    if !stdin_text.trim().is_empty() {
        prompt.push_str(&format!("\n\n<stdin>\n{}\n</stdin>", stdin_text.trim_end()));
    }
    for image in &args.images {
        let abs = image.canonicalize().map_err(|e| format!("{}: {e}", image.display()))?;
        prompt.push_str(&format!("\n{}{}]", crate::tools::media::IMAGE_MARKER, abs.display()));
    }
    if let Some(schema_path) = &args.output_schema {
        let schema = std::fs::read_to_string(schema_path).map_err(|e| format!("{}: {e}", schema_path.display()))?;
        serde_json::from_str::<serde_json::Value>(&schema).map_err(|e| format!("output schema is not valid JSON: {e}"))?;
        prompt.push_str(&format!(
            "\n\nYour final answer must be only a JSON value (no prose, no code fences) that matches this JSON Schema:\n{schema}"
        ));
    }
    Ok(prompt)
}

/// Son cevaptan JSON değerini çıkarır (``` çitlerini tolere eder).
pub fn extract_json(text: &str) -> Option<serde_json::Value> {
    let trimmed = text.trim();
    let inner = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|t| t.trim_end().strip_suffix("```"))
        .unwrap_or(trimmed);
    serde_json::from_str(inner.trim()).ok().or_else(|| {
        let start = trimmed.find(['{', '['])?;
        let end = trimmed.rfind(['}', ']'])?;
        serde_json::from_str(&trimmed[start..=end]).ok()
    })
}

/// Hafif JSON şeması denetimi: tür, zorunlu alanlar, enum ve iç içe özellikler.
pub fn check_schema(value: &serde_json::Value, schema: &serde_json::Value, at: &str) -> Result<(), String> {
    use serde_json::Value;
    if let Some(kind) = schema.get("type").and_then(Value::as_str) {
        let ok = match kind {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "number" => value.is_number(),
            "integer" => value.is_i64() || value.is_u64(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            _ => true,
        };
        if !ok {
            return Err(format!("{at}: expected {kind}"));
        }
    }
    if let Some(options) = schema.get("enum").and_then(Value::as_array) {
        if !options.contains(value) {
            return Err(format!("{at}: must be one of {}", Value::Array(options.clone())));
        }
    }
    if let (Some(obj), Some(props)) = (value.as_object(), schema.get("properties").and_then(Value::as_object)) {
        for key in schema.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
            if !obj.contains_key(key) {
                return Err(format!("{at}: missing required field '{key}'"));
            }
        }
        for (key, sub) in props {
            if let Some(v) = obj.get(key) {
                check_schema(v, sub, &format!("{at}.{key}"))?;
            }
        }
    }
    if let (Some(items), Some(sub)) = (value.as_array(), schema.get("items")) {
        for (i, v) in items.iter().enumerate() {
            check_schema(v, sub, &format!("{at}[{i}]"))?;
        }
    }
    Ok(())
}

fn human_progress(ev: &AgentEvent) -> Option<String> {
    match ev {
        AgentEvent::ToolStarted { name, args_preview, .. } => {
            let (verb, target) = crate::tui::format_tool_label(name, args_preview);
            Some(format!("• {verb} {target}"))
        }
        AgentEvent::ToolFinished { ok: false, summary, .. } => Some(format!("  └ failed: {summary}")),
        AgentEvent::ContextCompacted { auto: true, .. } => Some("• context compacted".into()),
        AgentEvent::ErrorEvent { message } => Some(format!("error: {message}")),
        _ => None,
    }
}

/// `exec` alt komutunu çalıştırır ve çıkış kodunu döner.
pub async fn run(args: ExecArgs) -> i32 {
    match run_inner(args).await {
        Ok(code) => code,
        Err(message) => {
            eprintln!("aumory exec: {message}");
            EXIT_USAGE
        }
    }
}

async fn open_engine(args: &ExecArgs) -> Result<Arc<AgentEngine>, String> {
    let workspace = args.workspace.canonicalize().map_err(|e| format!("{}: {e}", args.workspace.display()))?;
    let mut cfg = AppConfig::load().map_err(|e| e.to_string())?;
    if let Some(model) = &args.model {
        cfg.active_model = model.clone();
    }
    if let Some(effort) = &args.effort {
        cfg.effort = parse_effort(effort).ok_or_else(|| format!("unknown effort '{effort}'"))?;
    }
    cfg.permission_mode = if args.full_auto {
        PermissionMode::FullAuto
    } else if let Some(p) = &args.permission {
        parse_permission(p).ok_or_else(|| format!("unknown permission mode '{p}'"))?
    } else {
        PermissionMode::ReadOnly
    };
    if cfg.active_model.trim().is_empty() {
        return Err("no model selected; run `aumory` once and use /connect, or pass --model".into());
    }
    let engine = AgentEngine::open(workspace, cfg).await.map_err(|e| e.to_string())?;
    if let Some(extra) = &args.append_system_prompt {
        engine.set_extra_instructions(extra.clone()).await;
    }
    Ok(engine)
}

async fn run_inner(args: ExecArgs) -> Result<i32, String> {
    if args.mode.as_deref() == Some("rpc") {
        let engine = open_engine(&args).await?;
        return Ok(run_rpc(engine).await);
    }
    let prompt = build_prompt(&args)?;
    let engine = open_engine(&args).await?;
    if !args.resume {
        engine.switch_conversation(None).await.map_err(|e| e.to_string())?;
    }

    let mut final_text = match run_one(&engine, &prompt, &args).await {
        Ok(text) => text,
        Err(code) => return Ok(code),
    };

    if let Some(schema_path) = &args.output_schema {
        let schema: serde_json::Value = std::fs::read_to_string(schema_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let problem = match extract_json(&final_text) {
            Some(v) => check_schema(&v, &schema, "$").err(),
            None => Some("the answer is not valid JSON".into()),
        };
        if let Some(problem) = problem {
            // Tek bir düzeltme turu: modele hatayı söyle.
            let fix = format!("Your final answer did not match the required JSON Schema ({problem}). Reply again with only the corrected JSON.");
            final_text = match run_one(&engine, &fix, &args).await {
                Ok(text) => text,
                Err(code) => return Ok(code),
            };
            match extract_json(&final_text).map(|v| check_schema(&v, &schema, "$")) {
                Some(Ok(())) => {}
                Some(Err(p)) => {
                    eprintln!("aumory exec: final answer still does not match the schema: {p}");
                    print_final(&final_text, &args);
                    return Ok(EXIT_AGENT_ERROR);
                }
                None => {
                    eprintln!("aumory exec: final answer is not JSON");
                    print_final(&final_text, &args);
                    return Ok(EXIT_AGENT_ERROR);
                }
            }
        }
        if let Some(v) = extract_json(&final_text) {
            final_text = serde_json::to_string_pretty(&v).unwrap_or(final_text);
        }
    }
    print_final(&final_text, &args);
    Ok(EXIT_OK)
}

fn print_final(text: &str, args: &ExecArgs) {
    if !args.json {
        let mut out = std::io::stdout();
        let _ = writeln!(out, "{}", text.trim_end());
        let _ = out.flush();
    }
    if let Some(path) = &args.output_last_message {
        if let Err(e) = std::fs::write(path, text) {
            eprintln!("aumory exec: cannot write {}: {e}", path.display());
        }
    }
}

/// Bir tur çalıştırır; olayları basar, onayları reddeder. Son cevabı döner.
async fn run_one(engine: &Arc<AgentEngine>, prompt: &str, args: &ExecArgs) -> Result<String, i32> {
    let mut rx = engine.subscribe();
    let runner = Arc::clone(engine);
    let prompt_owned = prompt.to_string();
    let mut turn = tokio::spawn(async move { runner.run_turn("exec", &prompt_owned).await });
    let deadline = tokio::time::sleep(Duration::from_secs(args.timeout.unwrap_or(u64::MAX / 4)));
    tokio::pin!(deadline);
    let json = args.json;
    let mut last_error: Option<String> = None;
    loop {
        tokio::select! {
            res = &mut turn => {
                // Kalan olayları da yaz.
                while let Ok(ev) = rx.try_recv() {
                    if let AgentEvent::ErrorEvent { message } = &ev {
                        last_error = Some(message.clone());
                    }
                    emit(&ev, json);
                }
                let already_shown = |e: &crate::types::AgentError| last_error.as_deref().is_some_and(|m| e.to_string().contains(m) || m.contains(&e.to_string()));
                return match res {
                    Ok(Ok(text)) => Ok(text),
                    Ok(Err(crate::types::AgentError::Cancelled)) => Err(EXIT_CANCELLED),
                    Ok(Err(e)) => {
                        if json || !already_shown(&e) {
                            eprintln!("aumory exec: {e}");
                        }
                        Err(EXIT_AGENT_ERROR)
                    }
                    Err(e) => {
                        eprintln!("aumory exec: {e}");
                        Err(EXIT_AGENT_ERROR)
                    }
                };
            }
            ev = rx.recv() => match ev {
                Ok(ev) => {
                    if let AgentEvent::ApprovalRequest { request_id, .. } = &ev {
                        engine.permissions().resolve(request_id, ApprovalDecision::Deny, "exec (non-interactive)");
                    }
                    if let AgentEvent::ErrorEvent { message } = &ev {
                        last_error = Some(message.clone());
                    }
                    emit(&ev, json);
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => {}
            },
            () = &mut deadline => {
                engine.cancel_active_turn().await;
                eprintln!("aumory exec: timed out after {}s", args.timeout.unwrap_or_default());
                return Err(EXIT_TIMEOUT);
            }
            _ = tokio::signal::ctrl_c() => {
                engine.cancel_active_turn().await;
                return Err(EXIT_CANCELLED);
            }
        }
    }
}

fn emit(ev: &AgentEvent, json: bool) {
    if json {
        if let Ok(line) = serde_json::to_string(ev) {
            let mut out = std::io::stdout();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
    } else if let Some(line) = human_progress(ev) {
        eprintln!("{line}");
    }
}

/// RPC modu: stdin JSONL komutlar, stdout JSONL olaylar. stdin kapanınca çıkar.
async fn run_rpc(engine: Arc<AgentEngine>) -> i32 {
    let (bridge_tx, mut bridge_rx) = broadcast::channel::<AgentEvent>(256);
    let bridge = crate::remote::LocalBridge::new(Arc::clone(&engine), engine.workspace().to_path_buf(), bridge_tx);
    let mut engine_rx = engine.subscribe();
    let writer = tokio::spawn(async move {
        loop {
            let ev = tokio::select! {
                ev = engine_rx.recv() => ev,
                ev = bridge_rx.recv() => ev,
            };
            match ev {
                Ok(ev) => emit(&ev, true),
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    emit(&AgentEvent::ErrorEvent { message: format!("{n} events were dropped (client too slow)") }, true)
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });
    emit(&AgentEvent::StatusUpdate { turn_id: String::new(), phase: "ready".into(), detail: env!("CARGO_PKG_VERSION").into() }, true);
    let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<ClientMessage>(&line) {
            Ok(msg) => bridge.handle(msg).await,
            Err(e) => emit(&AgentEvent::ErrorEvent { message: format!("invalid command: {e}") }, true),
        }
    }
    // stdin kapandı: çalışan turu bitir ve çık.
    engine.cancel_active_turn().await;
    crate::tools::process::stop_all().await;
    writer.abort();
    EXIT_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_is_extracted_from_fences_and_prose() {
        assert_eq!(extract_json("```json\n{\"a\":1}\n```"), Some(json!({"a": 1})));
        assert_eq!(extract_json("Here it is: {\"a\": [1]} done"), Some(json!({"a": [1]})));
        assert_eq!(extract_json("nothing"), None);
    }

    #[test]
    fn schema_check_reports_first_problem() {
        let schema = json!({"type": "object", "required": ["name", "tags"], "properties": {
            "name": {"type": "string"}, "level": {"enum": ["low", "high"]},
            "tags": {"type": "array", "items": {"type": "string"}}}});
        assert!(check_schema(&json!({"name": "x", "tags": ["a"]}), &schema, "$").is_ok());
        assert_eq!(check_schema(&json!({"name": "x"}), &schema, "$").unwrap_err(), "$: missing required field 'tags'");
        assert!(check_schema(&json!({"name": 1, "tags": []}), &schema, "$").unwrap_err().contains("$.name"));
        assert!(check_schema(&json!({"name": "x", "tags": [2]}), &schema, "$").unwrap_err().contains("$.tags[0]"));
        assert!(check_schema(&json!({"name": "x", "tags": [], "level": "mid"}), &schema, "$").is_err());
    }

    #[test]
    fn permission_names_parse() {
        assert_eq!(parse_permission("full-auto"), Some(PermissionMode::FullAuto));
        assert_eq!(parse_permission("read_only"), Some(PermissionMode::ReadOnly));
        assert_eq!(parse_permission("yolo"), None);
    }
}
