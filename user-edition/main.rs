//! Binary-only Aumory distribution. No local authentication or relay overrides.
use agent::{
    account::{self, Session},
    config::AppConfig,
    engine::AgentEngine,
    remote::run_remote_bridge_with_status,
    tui::{run_plain_repl, run_tui, TuiLaunchConfig},
};
use anyhow::Result;
use clap::{Parser, ValueEnum};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{broadcast, watch};

#[derive(Clone, Copy, ValueEnum)]
enum Action {
    Run,
    Login,
    Logout,
}

#[derive(Parser)]
#[command(version, about = "Aumory • Google ile bağlantılı terminal ajanı")]
struct Cli {
    #[arg(default_value = "run")]
    action: Action,
    #[arg(long, default_value = ".")]
    workspace: PathBuf,
    #[arg(long)]
    plain: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    account::enable()?;
    if matches!(cli.action, Action::Logout) {
        Session::logout().await?;
        println!("Bu cihazdaki oturum bilgisi silindi.");
        return Ok(());
    }
    let workspace = cli.workspace.canonicalize()?;
    anyhow::ensure!(workspace.is_dir(), "Çalışma alanı bir klasör olmalı");
    let login = matches!(cli.action, Action::Login);
    let session = Session::start(&workspace, login).await?;
    let result = if login {
        println!("Google hesabı doğrulandı. Başlatmak için aumory çalıştırın.");
        Ok(())
    } else {
        run(session, workspace, cli.plain).await
    };
    session.end().await;
    result
}

async fn run(session: &'static Session, workspace: PathBuf, plain: bool) -> Result<()> {
    let engine = AgentEngine::open(workspace.clone(), AppConfig::load()?).await?;
    let (events, _) = broadcast::channel(256);
    let (online, status) = watch::channel(false);
    let relay = tokio::spawn(run_remote_bridge_with_status(
        session.credentials(),
        Arc::clone(&engine),
        workspace,
        events,
        Some(online),
    ));
    let ui = async {
        if plain {
            run_plain_repl(engine.clone()).await
        } else {
            run_tui(
                engine.clone(),
                TuiLaunchConfig {
                    relay_url: account::API.into(),
                    remote_status_rx: Some(status),
                    ..Default::default()
                },
            )
            .await
        }
    };
    let monitor_engine = engine.clone();
    let mut monitor = tokio::spawn(async move { session.monitor(&monitor_engine).await });
    let result = tokio::select! {
        result = ui => result.map_err(Into::into),
        result = &mut monitor => result?,
        _ = tokio::signal::ctrl_c() => Ok(()),
    };
    monitor.abort();
    relay.abort();
    engine.cancel_active_turn().await;
    result
}

#[test]
fn cannot_override_server_or_bypass_login() {
    for flag in [
        "--offline",
        "--server",
        "--code",
        "--headless",
        "--password",
    ] {
        assert!(Cli::try_parse_from(["aumory", "run", flag, "x"]).is_err());
        assert!(Cli::try_parse_from(["aumory", "run", flag]).is_err());
    }
    assert!(Cli::try_parse_from(["aumory", "run", "--plain"]).is_ok());
}
