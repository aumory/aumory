
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use clap::{Parser, Subcommand};
use tokio::sync::broadcast;

use agent::config::AppConfig;
use agent::engine::AgentEngine;
use agent::mcp::{McpConfigFile, McpServerConfig};
use agent::remote::{
    open_browser, pair_init_and_poll, pair_web_url,
    run_remote_supervisor, start_localhost_portal, DeviceCredentials,
};
use agent::skills::SkillManager;
use agent::tui::{render_qr_ascii, run_plain_repl, run_tui, TuiLaunchConfig};

const DEFAULT_SERVER_URL: &str = "https://api.aumory.com";

fn default_server_url() -> String {
    std::env::var("CODEAGENT_SERVER_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_SERVER_URL.to_string())
}

#[derive(Parser)]
#[command(name = "agent", version, about = "Local coding agent")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
    /// Görevi etkileşimsiz çalıştır ve son cevabı yazdır (`exec` kısa yolu).
    #[arg(short = 'p', long = "print", global = false)]
    print: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a task non-interactively (final answer on stdout; --json for JSONL events; --mode rpc for a JSON protocol)
    Exec(agent::headless::ExecArgs),
    /// Run the agent (default)
    Run {
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
        #[arg(long)]
        plain: bool,
        #[arg(long)]
        headless: bool,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        server: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        effort: Option<String>,
        #[arg(long)]
        mode: Option<String>,
    },
    /// Login to remote server and bind this machine
    Login {
        #[arg(long, default_value = DEFAULT_SERVER_URL)]
        server: String,
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
    },
    /// Pair this machine with a remote server via Google and QR
    Pair {
        #[arg(long, default_value = DEFAULT_SERVER_URL)]
        server: String,
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
    },
    /// Manage MCP servers
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Manage skills
    Skills {
        #[command(subcommand)]
        action: SkillAction,
    },
    /// Show config
    Config,
    /// Update to the latest release (or --version vX.Y.Z)
    Update {
        #[arg(long)]
        version: Option<String>,
    },
    /// Check installation, config, provider and tool health
    Doctor {
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
    },
    /// Print a shell completion script (bash, zsh, fish, powershell, elvish)
    Completion { shell: clap_complete::Shell },
    /// Trust this project (enables its hooks, custom tools and MCP servers); --revoke to distrust
    Trust {
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
        #[arg(long)]
        revoke: bool,
    },
}

#[derive(Subcommand)]
enum McpAction {
    List,
    Add {
        name: String,
        command_or_url: String,
        #[arg(last = true)]
        args: Vec<String>,
        #[arg(long)]
        http: bool,
    },
    Remove { name: String },
    Enable { name: String },
    Disable { name: String },
}

#[derive(Subcommand)]
enum SkillAction {
    List,
    Install { name: String, url: String },
    Remove { name: String },
    Enable { name: String },
    Disable { name: String },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    if let Some(prompt) = cli.print.clone() {
        let args = agent::headless::ExecArgs::from_prompt(prompt);
        let code = tokio::runtime::Runtime::new()?.block_on(agent::headless::run(args));
        std::process::exit(code);
    }

    match cli.command {
        Some(Commands::Update { version }) => {
            let rt = tokio::runtime::Runtime::new()?;
            match rt.block_on(agent::update::run_update(version)) {
                Ok(msg) => println!("{msg}"),
                Err(e) => {
                    eprintln!("update failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some(Commands::Doctor { workspace }) => {
            let rt = tokio::runtime::Runtime::new()?;
            println!("{}", rt.block_on(agent::update::doctor(&workspace)));
        }
        Some(Commands::Completion { shell }) => {
            use clap::CommandFactory;
            clap_complete::generate(shell, &mut Cli::command(), "aumory", &mut std::io::stdout());
        }
        Some(Commands::Trust { workspace, revoke }) => {
            agent::trust::set(&workspace, !revoke).map_err(|e| anyhow::anyhow!(e))?;
            println!("{} is now {}.", workspace.canonicalize().unwrap_or(workspace.clone()).display(), if revoke { "untrusted" } else { "trusted" });
        }
        Some(Commands::Exec(args)) => {
            let code = tokio::runtime::Runtime::new()?.block_on(agent::headless::run(args));
            std::process::exit(code);
        }
        Some(Commands::Run {
            workspace,
            plain,
            headless,
            offline,
            server,
            model,
            effort,
            mode,
        }) => {
            run_cmd(workspace, plain, headless, offline, server, model, effort, mode)?;
        }
        Some(Commands::Login {server,workspace}) | Some(Commands::Pair {server,workspace}) => {
            let url=if server==DEFAULT_SERVER_URL {default_server_url()}else{server};
            let creds=browser_sign_in_and_pair(&url,&workspace)?;
            println!("Paired {}",creds.device_id);
        }
        Some(Commands::Mcp { action }) => {
            let mcp_path = AppConfig::home_dir()?.join(".codeagent").join("mcp.json");
            let mut config =
                McpConfigFile::load_from(&mcp_path).context("failed to load mcp config")?;
            match action {
                McpAction::List => {
                    for server in &config.servers {
                        println!(
                            "{}: {} ({})",
                            server.name,
                            server
                                .command
                                .as_deref()
                                .unwrap_or(server.url.as_deref().unwrap_or("")),
                            if server.enabled { "enabled" } else { "disabled" }
                        );
                    }
                }
                McpAction::Add {
                    name,
                    command_or_url,
                    args,
                    http,
                } => {
                    let transport = if http {
                        shared::McpTransport::Http
                    } else {
                        shared::McpTransport::Stdio
                    };
                    let server = McpServerConfig {
                        name: name.clone(),
                        transport,
                        command: if http {
                            None
                        } else {
                            Some(command_or_url.clone())
                        },
                        args,
                        env: std::collections::HashMap::new(),
                        url: if http {
                            Some(command_or_url.clone())
                        } else {
                            None
                        },
                        bearer_token_env: None,
                        enabled: true,
                        description: String::new(),
                        timeout_secs: 30,
                    };
                    config.servers.retain(|s| s.name != name);
                    config.servers.push(server);
                    config
                        .save_to(&mcp_path)
                        .context("failed to save mcp config")?;
                    println!("MCP server '{name}' added.");
                }
                McpAction::Remove { name } => {
                    let before = config.servers.len();
                    config.servers.retain(|s| s.name != name);
                    if config.servers.len() < before {
                        config
                            .save_to(&mcp_path)
                            .context("failed to save mcp config")?;
                        println!("MCP server '{name}' removed.");
                    } else {
                        anyhow::bail!("MCP server '{name}' not found.");
                    }
                }
                McpAction::Enable { name } => {
                    if let Some(server) = config.servers.iter_mut().find(|s| s.name == name) {
                        server.enabled = true;
                        config
                            .save_to(&mcp_path)
                            .context("failed to save mcp config")?;
                        println!("MCP server '{name}' enabled.");
                    } else {
                        anyhow::bail!("MCP server '{name}' not found.");
                    }
                }
                McpAction::Disable { name } => {
                    if let Some(server) = config.servers.iter_mut().find(|s| s.name == name) {
                        server.enabled = false;
                        config
                            .save_to(&mcp_path)
                            .context("failed to save mcp config")?;
                        println!("MCP server '{name}' disabled.");
                    } else {
                        anyhow::bail!("MCP server '{name}' not found.");
                    }
                }
            }
        }
        Some(Commands::Skills { action }) => {
            let global_skills = AppConfig::home_dir()?.join(".codeagent").join("skills");
            let manager =
                SkillManager::discover(&global_skills, None).context("failed to discover skills")?;
            match action {
                SkillAction::List => {
                    for skill in manager.list() {
                        println!(
                            "{}: {} ({})",
                            skill.name,
                            skill.description,
                            if skill.enabled { "enabled" } else { "disabled" }
                        );
                    }
                }
                SkillAction::Install { name, url } => {
                    let rt = tokio::runtime::Runtime::new()?;
                    match rt.block_on(manager.install_from_url(&global_skills, &name, &url)) {
                        Ok(info) => println!("Skill '{}' installed from {}.", info.name, url),
                        Err(e) => anyhow::bail!("Failed to install skill: {e}"),
                    }
                }
                SkillAction::Remove { name } => match manager.remove(&name) {
                    Ok(true) => println!("Skill '{name}' removed."),
                    Ok(false) => anyhow::bail!("Skill '{name}' not found."),
                    Err(e) => anyhow::bail!("Failed to remove skill: {e}"),
                },
                SkillAction::Enable { name } => {
                    if manager.set_enabled(&name, true) {
                        println!("Skill '{name}' enabled.");
                    } else {
                        anyhow::bail!("Skill '{name}' not found.");
                    }
                }
                SkillAction::Disable { name } => {
                    if manager.set_enabled(&name, false) {
                        println!("Skill '{name}' disabled.");
                    } else {
                        anyhow::bail!("Skill '{name}' not found.");
                    }
                }
            }
        }
        Some(Commands::Config) => {
            let cfg = AppConfig::load()?;
            println!("{}", cfg.to_toml()?);
        }
        None => {
            run_cmd(PathBuf::from("."), false, false, false, None, None, None, None)?;
        }
    }

    Ok(())
}

fn browser_sign_in_and_pair(server: &str, workspace: &Path) -> anyhow::Result<DeviceCredentials> {
    let rt = tokio::runtime::Runtime::new()?;
    let creds = rt
        .block_on(pair_init_and_poll(server, workspace, |init| {
            let web_url = pair_web_url(server, init);
            println!("\nTarayicida Google hesabinizla giris yaparak bu cihazi baglayin:\n");
            if let Ok(qr) = render_qr_ascii(&web_url) {
                println!("{qr}");
            }
            println!("Web giris linki : {web_url}");
            println!("Kisa kod        : {}", init.short_code);
            println!("Onay bekleniyor ({} sn)...\n", init.expires_in);
            open_browser(&web_url);
        }))
        .context("browser login/pairing failed")?;
    Ok(creds)
}

#[allow(clippy::too_many_arguments)]
fn run_cmd(
    workspace: PathBuf,
    plain: bool,
    headless: bool,
    offline: bool,
    server: Option<String>,
    model: Option<String>,
    effort: Option<String>,
    mode: Option<String>,
) -> anyhow::Result<()> {
    let mut cfg = AppConfig::load().context("failed to load config")?;

    if let Some(m) = model {
        cfg.active_model = m;
    }
    if let Some(e) = effort {
        cfg.effort = match e.as_str() {
            "off" => shared::ThinkingLevel::Off,
            "low" => shared::ThinkingLevel::Low,
            "medium" => shared::ThinkingLevel::Medium,
            "high" => shared::ThinkingLevel::High,
            "xhigh" => shared::ThinkingLevel::Xhigh,
            _ => cfg.effort,
        };
    }
    if let Some(m) = mode {
        cfg.permission_mode = match m.as_str() {
            "read_only" => shared::PermissionMode::ReadOnly,
            "ask" => shared::PermissionMode::Ask,
            "auto_edit" => shared::PermissionMode::AutoEdit,
            "full_auto" => shared::PermissionMode::FullAuto,
            _ => cfg.permission_mode,
        };
    }

    let rt = tokio::runtime::Runtime::new()?;
    let engine = rt.block_on(AgentEngine::open(workspace.clone(), cfg))?;

    let creds = if offline {None} else {DeviceCredentials::load().ok().filter(|c|server.as_ref().is_none_or(|url|url.trim_end_matches('/')==c.server_url.trim_end_matches('/')))};

    let (events_tx, _) = broadcast::channel(256);
    let relay_url = server
        .clone()
        .or_else(|| creds.as_ref().map(|c| c.server_url.clone()))
        .unwrap_or_else(default_server_url);

    if headless {
        let (creds_tx, creds_rx) = tokio::sync::watch::channel(creds.clone());
        let (status_tx, status_rx) = tokio::sync::watch::channel(false);
        rt.block_on(async move {
            if let Ok(addr) = start_localhost_portal(
                relay_url.clone(),
                workspace.clone(),
                creds_tx,
                status_rx,
            )
            .await
            {
                println!("Local login/QR portal: http://{addr}");
            }
            if let Some(ref c) = creds {
                println!(
                    "Headless agent running: device={} server={} workspace={}",
                    c.device_id,
                    c.server_url,
                    workspace.display()
                );
            } else {
                println!("Headless agent waiting for login/QR pairing via localhost portal...");
            }
            tokio::select! {
                _ = run_remote_supervisor(creds_rx, status_tx, engine, workspace, events_tx) => {}
                _ = tokio::signal::ctrl_c() => {
                    println!("Shutting down headless agent.");
                }
            }
        });
        return Ok(());
    }

    rt.block_on(async move {
        let (creds_tx, creds_rx) = tokio::sync::watch::channel(creds);
        let (status_tx, status_rx) = tokio::sync::watch::channel(false);

        let local_portal_url = start_localhost_portal(
            relay_url.clone(),
            workspace.clone(),
            creds_tx.clone(),
            status_rx.clone(),
        )
        .await
        .ok()
        .map(|addr| format!("http://{addr}"));

        let supervisor = tokio::spawn({
            let engine_bg = Arc::clone(&engine);
            let ws_bg = workspace.clone();
            let tx_bg = events_tx.clone();
            async move {
                run_remote_supervisor(creds_rx, status_tx, engine_bg, ws_bg, tx_bg).await;
            }
        });

        let ui_res = if plain {
            if let Some(ref url) = local_portal_url {
                println!("Local login/QR portal: {url}");
            }
            run_plain_repl(engine).await
        } else {
            run_tui(
                engine,
                TuiLaunchConfig {
                    initial_pair: None,
                    relay_url,
                    local_portal_url,
                    remote_status_rx: Some(status_rx),
                    creds_tx: Some(creds_tx),
                },
            )
            .await
        };

        supervisor.abort();
        // Arka planda bırakılan süreçler ajanla birlikte kapanır.
        agent::tools::process::stop_all().await;
        ui_res
    })?;

    Ok(())
}
