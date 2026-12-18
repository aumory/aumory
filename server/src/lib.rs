pub mod auth;
pub mod db;
pub mod pairing;
pub mod relay;

use std::sync::Arc;

use axum::Router;
use tower_http::{cors::CorsLayer, services::ServeDir};

use crate::db::Database;
use crate::relay::RelayHub;

/// Shared application state.
#[derive(Clone)]
pub struct AppState {
    pub db: Arc<Database>,
    pub hub: Arc<RelayHub>,
    pub jwt_secret: String,
}

/// Build the Axum router with all API and WebSocket routes.
pub fn build_router(state: Arc<AppState>, web_dir: Option<std::path::PathBuf>) -> Router {
    let api = Router::new()
        .route("/api/auth/register", axum::routing::post(auth::register))
        .route("/api/auth/login", axum::routing::post(auth::login))
        .route("/api/devices", axum::routing::get(auth::list_devices))
        .route(
            "/api/devices/:device_id",
            axum::routing::delete(auth::delete_device),
        )
        .route("/api/pair/init", axum::routing::post(pairing::init_pairing))
        .route(
            "/api/pair/web-session",
            axum::routing::post(pairing::web_session_pairing),
        )
        .route(
            "/api/pair/agent-bind",
            axum::routing::post(pairing::agent_bind_pairing),
        )
        .route(
            "/api/pair/poll/:pair_id",
            axum::routing::get(pairing::poll_pairing),
        )
        .route(
            "/api/pair/claim",
            axum::routing::post(pairing::claim_pairing),
        )
        .route("/api/qr", axum::routing::get(pairing::qr_svg_endpoint))
        .route("/ws/agent", axum::routing::get(relay::agent_ws))
        .route("/ws/client/:device_id", axum::routing::get(relay::client_ws))
        .with_state(state);

    let mut router = api.layer(CorsLayer::permissive());

    if let Some(dir) = web_dir {
        if dir.is_dir() {
            router = router.fallback_service(ServeDir::new(dir));
        }
    }

    router
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{header, Request, StatusCode};
    use futures_util::{SinkExt, StreamExt};
    use http_body_util::BodyExt;
    use serde::de::DeserializeOwned;
    use serde_json::json;
    use tokio::net::TcpListener;
    use tower::ServiceExt;

    fn test_state() -> Arc<AppState> {
        let db = Arc::new(Database::open_in_memory().expect("db"));
        let hub = Arc::new(RelayHub::new());
        let jwt_secret = "test-secret".to_string();
        Arc::new(AppState {
            db,
            hub,
            jwt_secret,
        })
    }

    async fn body_json<T: DeserializeOwned>(body: Body) -> T {
        let bytes = body.collect().await.expect("body").to_bytes();
        serde_json::from_slice(&bytes).expect("json")
    }

    #[tokio::test]
    async fn test_register_login_jwt() {
        let state = test_state();
        let app = build_router(state.clone(), None);

        // Register
        let req = Request::builder()
            .method("POST")
            .uri("/api/auth/register")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"username":"alice","password":"secret123"}).to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::CREATED);
        let auth: shared::AuthResponse = body_json(resp.into_body()).await;
        assert!(!auth.token.is_empty());

        // Login
        let req = Request::builder()
            .method("POST")
            .uri("/api/auth/login")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"username":"alice","password":"secret123"}).to_string(),
            ))
            .expect("req");
        let resp = app.oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let auth2: shared::AuthResponse = body_json(resp.into_body()).await;
        assert_eq!(auth2.username, "alice");

        // Verify JWT
        let user_id = crate::auth::verify_jwt(&auth.token, &state.jwt_secret).expect("jwt");
        assert!(!user_id.is_empty());
    }

    #[tokio::test]
    async fn test_full_pairing_flow() {
        let state = test_state();
        let app = build_router(state.clone(), None);

        // Register user
        let req = Request::builder()
            .method("POST")
            .uri("/api/auth/register")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"username":"bob","password":"pass1234"}).to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let auth: shared::AuthResponse = body_json(resp.into_body()).await;

        // Init pairing
        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/init")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "hostname":"test-host",
                    "os":"linux",
                    "workspace_path":"/tmp/test",
                    "agent_version":"0.1.0"
                })
                .to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let pair: shared::PairInitResponse = body_json(resp.into_body()).await;
        assert!(!pair.short_code.is_empty());

        // Claim pairing
        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/claim")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {}", auth.token))
            .body(Body::from(
                json!({"short_code": pair.short_code}).to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let device: shared::DeviceInfo = body_json(resp.into_body()).await;
        assert!(!device.device_id.is_empty());

        // Poll pairing (one-time read)
        let req = Request::builder()
            .uri(format!("/api/pair/poll/{}", pair.pair_id))
            .body(Body::empty())
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let poll: serde_json::Value = body_json(resp.into_body()).await;
        assert_eq!(poll["status"], "claimed");
        assert!(poll["device_token"].is_string());

        // Second poll should be pending (token cleared)
        let req = Request::builder()
            .uri(format!("/api/pair/poll/{}", pair.pair_id))
            .body(Body::empty())
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let poll2: serde_json::Value = body_json(resp.into_body()).await;
        assert_eq!(poll2["status"], "pending");

        // List devices
        let req = Request::builder()
            .uri("/api/devices")
            .header("authorization", format!("Bearer {}", auth.token))
            .body(Body::empty())
            .expect("req");
        let resp = app.oneshot(req).await.expect("resp");
        let devices: Vec<shared::DeviceInfo> = body_json(resp.into_body()).await;
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].device_id, device.device_id);
    }

    #[tokio::test]
    async fn test_web_session_and_agent_bind_flow() {
        let state = test_state();
        let app = build_router(state.clone(), None);

        // Register user
        let req = Request::builder()
            .method("POST")
            .uri("/api/auth/register")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"username":"carol","password":"pass1234"}).to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let auth: shared::AuthResponse = body_json(resp.into_body()).await;

        // Create web pairing session
        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/web-session")
            .header("authorization", format!("Bearer {}", auth.token))
            .header("origin", "http://192.168.1.50:3000")
            .body(Body::empty())
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let session: pairing::WebPairSessionResponse = body_json(resp.into_body()).await;
        assert_eq!(session.expires_in, 300);
        assert!(session
            .qr_payload
            .starts_with("codeagent://pair?server=http://192.168.1.50:3000&id="));
        assert!(session.qr_svg.starts_with("<svg "));
        assert!(session.qr_svg.ends_with("</svg>"));

        // Agent binds with the short code (without dash, lowercase to test normalization)
        let compact_code = session.short_code.replace('-', "").to_lowercase();
        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/agent-bind")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "short_code": compact_code,
                    "hostname": "dev-win",
                    "os": "windows",
                    "workspace_path": "C:/code",
                    "agent_version": "0.1.0"
                })
                .to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let claim: shared::PairClaimResult = body_json(resp.into_body()).await;
        assert!(!claim.device_id.is_empty());
        assert_eq!(claim.device_token.len(), 64);

        // Re-binding the same code fails with 409 CONFLICT
        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/agent-bind")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "short_code": session.short_code,
                    "hostname": "dev-win",
                    "os": "windows",
                    "workspace_path": "C:/code",
                    "agent_version": "0.1.0"
                })
                .to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // Device appears under Carol's account
        let req = Request::builder()
            .uri("/api/devices")
            .header("authorization", format!("Bearer {}", auth.token))
            .body(Body::empty())
            .expect("req");
        let resp = app.oneshot(req).await.expect("resp");
        let devices: Vec<shared::DeviceInfo> = body_json(resp.into_body()).await;
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].device_id, claim.device_id);
        assert_eq!(devices[0].hostname, "dev-win");
    }

    #[tokio::test]
    async fn test_qr_svg_endpoint() {
        let state = test_state();
        let app = build_router(state, None);

        let req = Request::builder()
            .uri("/api/qr?data=codeagent%3A%2F%2Fpair%3Fid%3D123%26code%3DABC-DEF")
            .body(Body::empty())
            .expect("req");
        let resp = app.oneshot(req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("image/svg+xml")
        );
        let bytes = resp.into_body().collect().await.expect("body").to_bytes();
        let svg = String::from_utf8(bytes.to_vec()).expect("utf8");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("<path d="));
    }

    #[tokio::test]
    async fn test_websocket_relay() {
        let state = test_state();
        let app = build_router(state.clone(), None);

        // Register and get JWT
        let req = Request::builder()
            .method("POST")
            .uri("/api/auth/register")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"username":"wsuser","password":"wspass1"}).to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let auth: shared::AuthResponse = body_json(resp.into_body()).await;

        // Init and claim pairing to get a device token
        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/init")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "hostname":"ws-host",
                    "os":"linux",
                    "workspace_path":"/tmp/ws",
                    "agent_version":"0.1.0"
                })
                .to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let pair: shared::PairInitResponse = body_json(resp.into_body()).await;

        let req = Request::builder()
            .method("POST")
            .uri("/api/pair/claim")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {}", auth.token))
            .body(Body::from(
                json!({"short_code": pair.short_code}).to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let _device: shared::DeviceInfo = body_json(resp.into_body()).await;

        let req = Request::builder()
            .uri(format!("/api/pair/poll/{}", pair.pair_id))
            .body(Body::empty())
            .expect("req");
        let resp = app.clone().oneshot(req).await.expect("resp");
        let poll: serde_json::Value = body_json(resp.into_body()).await;
        let device_token = poll["device_token"].as_str().expect("token").to_string();
        let device_id = poll["device_id"].as_str().expect("device_id").to_string();

        // Start server on ephemeral port
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let app_for_serve = app.clone();
        tokio::spawn(async move {
            axum::serve(listener, app_for_serve).await.expect("serve");
        });

        // Connect agent
        let agent_uri = format!("ws://{}/ws/agent?token={}", addr, device_token);
        let (mut agent_ws, _) = tokio_tungstenite::connect_async(agent_uri)
            .await
            .expect("agent ws");

        // Wait briefly for agent registration and confirm device is Online.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(state.hub.is_online(&device_id));

        // Connect client
        let client_uri = format!("ws://{}/ws/client/{}?token={}", addr, device_id, auth.token);
        let (mut client_ws, _) = tokio_tungstenite::connect_async(client_uri)
            .await
            .expect("client ws");

        // Agent receives automatic SyncState when client connects without cached snapshot
        let first_msg = agent_ws.next().await.expect("sync msg").expect("ws msg");
        if let tungstenite::Message::Text(text) = first_msg {
            let parsed: shared::ClientMessage = serde_json::from_str(&text).expect("sync");
            assert_eq!(parsed, shared::ClientMessage::SyncState);
        } else {
            panic!("expected text frame for sync_state");
        }

        // Client sends prompt
        let prompt = shared::ClientMessage::SendPrompt {
            session_id: "s1".to_string(),
            text: "hello".to_string(),
        };
        client_ws
            .send(tungstenite::Message::Text(
                serde_json::to_string(&prompt).expect("json"),
            ))
            .await
            .expect("send");

        // Agent receives prompt
        let msg = agent_ws.next().await.expect("msg").expect("ws msg");
        if let tungstenite::Message::Text(text) = msg {
            let cmd: shared::ClientMessage = serde_json::from_str(&text).expect("client msg");
            assert_eq!(cmd, prompt);
        } else {
            panic!("expected text frame for send_prompt");
        }

        // Agent replies with content delta
        let delta = shared::AgentEvent::ContentDelta {
            turn_id: "t1".to_string(),
            text: "world".to_string(),
        };
        agent_ws
            .send(tungstenite::Message::Text(
                serde_json::to_string(&delta).expect("json"),
            ))
            .await
            .expect("send");

        // Client receives delta
        let msg = client_ws.next().await.expect("msg").expect("ws msg");
        if let tungstenite::Message::Text(text) = msg {
            let event: shared::AgentEvent = serde_json::from_str(&text).expect("event");
            assert_eq!(event, delta);
        } else {
            panic!("expected text frame for content_delta");
        }
    }

    #[tokio::test]
    async fn test_delete_device_enforces_ownership_and_web_session_cannot_be_claimed() {
        let state = test_state();
        let app = build_router(state.clone(), None);

        // Register two distinct users: owner + attacker.
        let owner: shared::AuthResponse = body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/auth/register")
                        .header("content-type", "application/json")
                        .body(Body::from(json!({"username":"owner","password":"pass1234"}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap()
                .into_body(),
        )
        .await;
        let other: shared::AuthResponse = body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/auth/register")
                        .header("content-type", "application/json")
                        .body(Body::from(json!({"username":"other","password":"pass1234"}).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap()
                .into_body(),
        )
        .await;

        // Owner creates a web pairing session.
        let web_pair: pairing::WebPairSessionResponse = body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/pair/web-session")
                        .header("authorization", format!("Bearer {}", owner.token))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
                .into_body(),
        )
        .await;

        // Trying to claim a web-session code via /api/pair/claim MUST fail with 400.
        let hijack = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/pair/claim")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {}", other.token))
                    .body(Body::from(json!({"short_code": web_pair.short_code}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hijack.status(), StatusCode::BAD_REQUEST);

        // Agent binds legitimately to owner's web session.
        let bound: shared::PairClaimResult = body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/pair/agent-bind")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "short_code": web_pair.short_code,
                                "hostname": "owner-box",
                                "os": "windows",
                                "workspace_path": "C:/proj",
                                "agent_version": "0.1.0"
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap()
                .into_body(),
        )
        .await;

        // Other user CANNOT delete owner's device (404).
        let del_other = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/devices/{}", bound.device_id))
                    .header("authorization", format!("Bearer {}", other.token))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_other.status(), StatusCode::NOT_FOUND);

        // Owner deletes device cleanly (204) and list becomes empty.
        let del_owner = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/devices/{}", bound.device_id))
                    .header("authorization", format!("Bearer {}", owner.token))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_owner.status(), StatusCode::NO_CONTENT);

        let devices: Vec<shared::DeviceInfo> = body_json(
            app.oneshot(
                Request::builder()
                    .uri("/api/devices")
                    .header("authorization", format!("Bearer {}", owner.token))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
            .into_body(),
        )
        .await;
        assert!(devices.is_empty());
    }
}
