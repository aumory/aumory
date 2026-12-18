use std::{env, path::PathBuf, sync::Arc};

use server::{build_router, db::Database, relay::RelayHub, AppState};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let bind = env::var("CODEAGENT_BIND").unwrap_or_else(|_| "0.0.0.0:3000".to_string());
    let db_path = env::var("CODEAGENT_DB").unwrap_or_else(|_| "codeagent.db".to_string());
    let web_dir = env::var("CODEAGENT_WEB_DIR")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            let default = PathBuf::from("web");
            if default.is_dir() {
                Some(default)
            } else {
                None
            }
        });
    let jwt_secret = env::var("CODEAGENT_JWT_SECRET").unwrap_or_else(|_| {
        // Generate a random fallback secret if not provided.
        use rand::Rng;
        let mut rng = rand::thread_rng();
        (0..32).map(|_| format!("{:02x}", rng.gen::<u8>())).collect::<String>()
    });

    let db = Arc::new(Database::open(&db_path)?);
    let hub = Arc::new(RelayHub::new());
    let state = Arc::new(AppState { db, hub, jwt_secret });

    let app = build_router(state, web_dir);

    tracing::info!("starting codeagent relay server on {}", bind);
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
