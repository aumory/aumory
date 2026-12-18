//! Live evaluation against a real model (dev tool, not shipped).
//!
//! Runs three scenarios in an isolated home and workspace and prints, per
//! turn: tokens, tool calls, seconds and the answer, plus pass/fail checks.
//!   1. memory: remember facts, recall them in a new chat, update one;
//!   2. continuity: work in one chat, continue it from a new chat;
//!   3. focus: finish a coding task with tests in Focus mode.
//!
//! Usage: CODEAGENT_HOME=<temp home with .codeagent/config.toml> cargo run --release --example eval

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use agent::config::AppConfig;
use agent::engine::AgentEngine;
use shared::{AgentEvent, AgentMode, PermissionMode};

struct Turn {
    tokens: u64,
    tools: Vec<String>,
    secs: f64,
    answer: String,
}

async fn turn(engine: &Arc<AgentEngine>, prompt: &str) -> Turn {
    let mut rx = engine.subscribe();
    let before = engine.tokens_used();
    let started = Instant::now();
    let answer = match engine.run_turn("eval", prompt).await {
        Ok(a) => a,
        Err(e) => format!("ERROR: {e}"),
    };
    let mut tools = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if let AgentEvent::ToolStarted { name, .. } = ev {
            tools.push(name);
        }
    }
    let t = Turn { tokens: engine.tokens_used() - before, tools, secs: started.elapsed().as_secs_f64(), answer };
    println!(
        "  > {prompt}\n    tokens={} tools={:?} secs={:.0}\n    answer: {}",
        t.tokens,
        t.tools,
        t.secs,
        t.answer.replace('\n', " ").chars().take(400).collect::<String>()
    );
    t
}

fn check(name: &str, ok: bool) -> bool {
    println!("  [{}] {name}", if ok { "PASS" } else { "FAIL" });
    ok
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let ws = PathBuf::from(std::env::var("EVAL_WORKSPACE")?);
    let only = std::env::var("EVAL_ONLY").unwrap_or_default();
    std::fs::create_dir_all(&ws)?;
    let engine = AgentEngine::open(ws.clone(), AppConfig::load()?).await?;
    engine.update_settings(None, None, None, Some(PermissionMode::FullAuto)).await?;
    let mut passed = 0;
    let mut total = 0;
    let mut score = |ok: bool| {
        total += 1;
        passed += usize::from(ok);
    };

    if only.is_empty() || only == "memory" {
        println!("\n== 1. memory");
        let a = turn(&engine, "Benim adım Deniz. Kodlarımda her zaman Rust kullanırım. Aumory adında bir yapay zekâ kodlama ajanı geliştiriyorum. Bunları hatırla.").await;
        score(check("saved with the memory tool", a.tools.iter().any(|t| t == "memory")));
        let all: String = engine.memories().iter().map(|m| m.text.to_lowercase()).collect::<Vec<_>>().join(" ");
        score(check("name, language and project all stored", all.contains("deniz") && all.contains("rust") && all.contains("aumory")));
        engine.switch_conversation(None).await?;
        let b = turn(&engine, "Adım ne, hangi dili kullanırım ve geliştirdiğim projenin adı ne? Kısa cevap ver.").await;
        let lower = b.answer.to_lowercase();
        score(check("new chat recalls name, language and project", lower.contains("deniz") && lower.contains("rust") && lower.contains("aumory")));
        score(check("no tool needed for always-on facts", !b.tools.iter().any(|t| t == "history")));
        let c = turn(&engine, "Artık Rust yerine Go kullanıyorum, bunu güncelle.").await;
        let mems = engine.memories();
        score(check("preference updated, not duplicated", c.tools.iter().any(|t| t == "memory") && mems.iter().any(|m| m.text.contains("Go")) && !mems.iter().any(|m| m.text.contains("Rust") && !m.text.contains("Go"))));
        for m in &mems {
            println!("    memory #{} {:?}: {}", m.id, m.kind, m.text);
        }
    }

    if only.is_empty() || only == "continuity" {
        println!("\n== 2. continuity");
        engine.switch_conversation(None).await?;
        engine.set_agent_mode(AgentMode::Build).await;
        let a = turn(&engine, "Çalışma klasöründe hello.py oluştur: çalıştırınca 'Merhaba' yazdırsın. Çalıştırıp dene.").await;
        score(check("first chat created hello.py", ws.join("hello.py").exists()));
        let _ = a;
        engine.switch_conversation(None).await?;
        let b = turn(&engine, "Önceki sohbetimizde hangi dosyayı oluşturduk? Ona greet(name) fonksiyonu ekle, 'Merhaba, <name>' döndürsün, sonra dene.").await;
        let code = std::fs::read_to_string(ws.join("hello.py")).unwrap_or_default();
        let explored = b.tools.iter().take_while(|t| *t != "edit_file" && *t != "write_file").any(|t| t == "list_dir" || t == "search_files");
        score(check("knew the old work without scanning the workspace", !explored));
        score(check("continued the same file", code.contains("def greet")));
        println!("    continuation cost: {} tokens", b.tokens);
        engine.switch_conversation(None).await?;
        let c = turn(&engine, "İlk sohbetimizde hello.py'yi çalıştırdığımızda konsolda tam olarak ne çıktı? Dosyayı tekrar çalıştırmadan, sohbet kaydından bul.").await;
        score(check("looked it up in the old chat with history", c.tools.iter().any(|t| t == "history")));
        score(check("answer has the recorded output", c.answer.contains("Merhaba")));
        score(check("did not rerun the program", !c.tools.iter().any(|t| t == "run_shell")));
        println!("    lookup cost: {} tokens", c.tokens);
    }

    if only.is_empty() || only == "focus" {
        println!("\n== 3. focus");
        engine.switch_conversation(None).await?;
        engine.set_agent_mode(AgentMode::Focus).await;
        let a = turn(&engine, "fizzbuzz.py yaz (1-100, 3'e bölünene Fizz, 5'e Buzz, ikisine FizzBuzz) ve test_fizzbuzz.py ile unittest testleri yaz. Testler python -m unittest ile geçmeli.").await;
        score(check("focus contract used", a.tools.iter().any(|t| t == "focus")));
        let tests = std::process::Command::new("python").args(["-m", "unittest", "-q"]).current_dir(&ws).output();
        let ok = tests.as_ref().is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stderr).contains("OK"));
        score(check("tests really pass", ok));
        let plan = engine.current_plan().await;
        score(check("all criteria checked", !plan.is_empty() && plan.iter().all(|s| s.status == shared::PlanStepStatus::Done)));
        let repeats = a.tools.len() - a.tools.iter().collect::<std::collections::HashSet<_>>().len();
        println!("    tool calls={} distinct names={} repeated names={repeats}", a.tools.len(), a.tools.len() - repeats);
        engine.set_agent_mode(AgentMode::Build).await;
    }

    println!("\nRESULT {passed}/{total} checks passed, total tokens {}", engine.tokens_used());
    Ok(())
}
