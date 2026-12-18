use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::StatusCode,
    response::IntoResponse,
};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use tokio::sync::mpsc;

use shared::{AgentEvent, ClientMessage, ThinkingLevel};

use crate::{auth::sha256_hex, AppState};

/// A connected agent socket.
#[derive(Clone)]
struct AgentConn {
    conn_id: String,
    tx: mpsc::UnboundedSender<String>,
    last_snapshot: Option<String>,
    last_models: Option<String>,
    last_providers: Option<String>,
    last_conversations: Option<String>,
    last_checkpoints: Option<String>,
    last_templates: Option<String>,
}

/// A connected remote client socket.
#[derive(Clone)]
struct ClientConn {
    id: String,
    tx: mpsc::UnboundedSender<String>,
}

/// In-memory routing hub for agents and clients.
#[derive(Default)]
pub struct RelayHub {
    agents: Mutex<HashMap<String, AgentConn>>,
    clients: Mutex<HashMap<String, Vec<ClientConn>>>,
}

impl RelayHub {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether a device currently has a live agent connection.
    pub fn is_online(&self, device_id: &str) -> bool {
        self.agents.lock().expect("hub lock").contains_key(device_id)
    }

    fn register_agent(&self, device_id: String, conn_id: String, tx: mpsc::UnboundedSender<String>) {
        let mut agents = self.agents.lock().expect("hub lock");
        agents.insert(
            device_id,
            AgentConn {
                conn_id,
                tx,
                last_snapshot: None,
                last_models: None,
                last_providers: None,
                last_conversations: None,
                last_checkpoints: None,
                last_templates: None,
            },
        );
    }

    fn unregister_agent(&self, device_id: &str, conn_id: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if agents.get(device_id).is_some_and(|a| a.conn_id == conn_id) {
            agents.remove(device_id);
        }
    }

    fn add_client(&self, device_id: String, client: ClientConn) {
        let mut clients = self.clients.lock().expect("hub lock");
        clients.entry(device_id).or_default().push(client);
    }

    fn remove_client(&self, device_id: &str, client_id: &str) {
        let mut clients = self.clients.lock().expect("hub lock");
        if let Some(list) = clients.get_mut(device_id) {
            list.retain(|c| c.id != client_id);
            if list.is_empty() {
                clients.remove(device_id);
            }
        }
    }

    fn broadcast_to_clients(&self, device_id: &str, frame: &str) {
        let clients = self.clients.lock().expect("hub lock");
        if let Some(list) = clients.get(device_id) {
            for client in list {
                let _ = client.tx.send(frame.to_string());
            }
        }
    }

    fn send_to_agent(&self, device_id: &str, frame: &str) -> bool {
        let agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get(device_id) {
            agent.tx.send(frame.to_string()).is_ok()
        } else {
            false
        }
    }

    fn cache_snapshot(&self, device_id: &str, frame: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get_mut(device_id) {
            agent.last_snapshot = Some(frame.to_string());
        }
    }

    fn cache_models(&self, device_id: &str, frame: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get_mut(device_id) {
            agent.last_models = Some(frame.to_string());
        }
    }

    /// Forcefully disconnect a device (used when unpaired/deleted).
    pub fn disconnect_device(&self, device_id: &str) {
        self.agents.lock().expect("hub lock").remove(device_id);
        self.clients.lock().expect("hub lock").remove(device_id);
    }

    fn cache_providers(&self, device_id: &str, frame: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get_mut(device_id) {
            agent.last_providers = Some(frame.to_string());
        }
    }

    fn cache_conversations(&self, device_id: &str, frame: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get_mut(device_id) {
            agent.last_conversations = Some(frame.to_string());
        }
    }

    fn cache_checkpoints(&self, device_id: &str, frame: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get_mut(device_id) {
            agent.last_checkpoints = Some(frame.to_string());
        }
    }

    fn cache_templates(&self, device_id: &str, frame: &str) {
        let mut agents = self.agents.lock().expect("hub lock");
        if let Some(agent) = agents.get_mut(device_id) {
            agent.last_templates = Some(frame.to_string());
        }
    }

    fn get_cached_frames(&self, device_id: &str) -> Vec<String> {
        let agents = self.agents.lock().expect("hub lock");
        let Some(agent) = agents.get(device_id) else {
            return Vec::new();
        };
        let mut frames = Vec::new();
        if let Some(ref s) = agent.last_snapshot {
            frames.push(s.clone());
        }
        if let Some(ref m) = agent.last_models {
            frames.push(m.clone());
        }
        if let Some(ref p) = agent.last_providers {
            frames.push(p.clone());
        }
        if let Some(ref c) = agent.last_conversations {
            frames.push(c.clone());
        }
        if let Some(ref cp) = agent.last_checkpoints {
            frames.push(cp.clone());
        }
        if let Some(ref t) = agent.last_templates {
            frames.push(t.clone());
        }
        frames
    }
}

#[derive(Debug, Deserialize)]
pub struct AgentQuery {
    pub token: String,
}

#[derive(Debug, Deserialize)]
pub struct ClientQuery {
    pub token: String,
}

/// GET /ws/agent?token=<device_token>
pub async fn agent_ws(
    State(state): State<Arc<AppState>>,
    Query(query): Query<AgentQuery>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    let token_hash = sha256_hex(&query.token);
    let (device_id, _user_id) = match state.db.verify_device_token_hash(&token_hash) {
        Ok(Some(pair)) => pair,
        _ => {
            return (StatusCode::UNAUTHORIZED, "invalid device token").into_response();
        }
    };

    ws.on_upgrade(move |socket| handle_agent(socket, state, device_id))
}

/// GET /ws/client/:device_id?token=<jwt>
pub async fn client_ws(
    State(state): State<Arc<AppState>>,
    axum::extract::Path(device_id): axum::extract::Path<String>,
    Query(query): Query<ClientQuery>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    let user_id = match extract_user_id_from_query(&query.token, &state.jwt_secret) {
        Ok(uid) => uid,
        Err(_) => return (StatusCode::UNAUTHORIZED, "invalid jwt").into_response(),
    };

    // Confirm device belongs to user.
    let devices = match state.db.list_devices_for_user(&user_id) {
        Ok(d) => d,
        Err(_) => return (StatusCode::INTERNAL_SERVER_ERROR, "db error").into_response(),
    };
    if !devices.iter().any(|d| d.device_id == device_id) {
        return (StatusCode::FORBIDDEN, "device not owned by user").into_response();
    }

    ws.on_upgrade(move |socket| handle_client(socket, state, device_id))
}

async fn handle_agent(socket: WebSocket, state: Arc<AppState>, device_id: String) {
    let (mut ws_sink, mut ws_stream) = socket.split();
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    let conn_id = uuid::Uuid::new_v4().to_string();

    state
        .hub
        .register_agent(device_id.clone(), conn_id.clone(), tx);

    // Outgoing frames to agent with 25s WebSocket Ping keepalive.
    let outgoing = tokio::spawn(async move {
        let mut ping = tokio::time::interval(std::time::Duration::from_secs(25));
        ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ping.tick().await;
        loop {
            tokio::select! {
                _ = ping.tick() => {
                    if ws_sink.send(Message::Ping(Vec::new())).await.is_err() {
                        break;
                    }
                }
                frame = rx.recv() => {
                    let Some(frame) = frame else { break; };
                    if ws_sink.send(Message::Text(frame)).await.is_err() {
                        break;
                    }
                }
            }
        }
    });

    // Incoming frames from agent.
    while let Some(Ok(msg)) = ws_stream.next().await {
        match msg {
            Message::Text(text) => {
                if let Ok(event) = serde_json::from_str::<AgentEvent>(&text) {
                    match &event {
                        AgentEvent::StateSnapshot { model, effort, .. } => {
                            state.hub.cache_snapshot(&device_id, &text);
                            let _ = state
                                .db
                                .update_device_meta(&device_id, model, effort_as_str(*effort));
                        }
                        AgentEvent::ModelFilesList { .. } => {
                            state.hub.cache_models(&device_id, &text);
                        }
                        AgentEvent::ProvidersList { .. } => {
                            state.hub.cache_providers(&device_id, &text);
                        }
                        AgentEvent::Conversations { .. } => {
                            state.hub.cache_conversations(&device_id, &text);
                        }
                        AgentEvent::Checkpoints { .. } => {
                            state.hub.cache_checkpoints(&device_id, &text);
                        }
                        AgentEvent::PromptTemplates { .. } => {
                            state.hub.cache_templates(&device_id, &text);
                        }
                        _ => {}
                    }
                    state.hub.broadcast_to_clients(&device_id, &text);
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    state.hub.unregister_agent(&device_id, &conn_id);
    outgoing.abort();
}

async fn handle_client(socket: WebSocket, state: Arc<AppState>, device_id: String) {
    let (mut ws_sink, mut ws_stream) = socket.split();
    let client_id = uuid::Uuid::new_v4().to_string();
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();

    state.hub.add_client(
        device_id.clone(),
        ClientConn {
            id: client_id.clone(),
            tx: tx.clone(),
        },
    );

    // Send cached snapshot / models / providers / conversations / checkpoints / templates if available.
    let cached_frames = state.hub.get_cached_frames(&device_id);
    if !cached_frames.is_empty() {
        for frame in cached_frames {
            let _ = ws_sink.send(Message::Text(frame)).await;
        }
    } else if state.hub.is_online(&device_id) {
        let sync = serde_json::to_string(&ClientMessage::SyncState).unwrap_or_default();
        state.hub.send_to_agent(&device_id, &sync);
    }

    // Outgoing frames to client with 25s WebSocket Ping keepalive.
    let outgoing = tokio::spawn(async move {
        let mut ping = tokio::time::interval(std::time::Duration::from_secs(25));
        ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ping.tick().await;
        loop {
            tokio::select! {
                _ = ping.tick() => {
                    if ws_sink.send(Message::Ping(Vec::new())).await.is_err() {
                        break;
                    }
                }
                frame = rx.recv() => {
                    let Some(frame) = frame else { break; };
                    if ws_sink.send(Message::Text(frame)).await.is_err() {
                        break;
                    }
                }
            }
        }
    });

    // Incoming frames from client -> forward to agent.
    while let Some(Ok(msg)) = ws_stream.next().await {
        match msg {
            Message::Text(text) => {
                if !state.hub.send_to_agent(&device_id, &text) {
                    let is_sync = matches!(
                        serde_json::from_str::<ClientMessage>(&text),
                        Ok(ClientMessage::SyncState)
                    );
                    if !is_sync {
                        if let Ok(err) = serde_json::to_string(&AgentEvent::ErrorEvent {
                            message: "Device is offline".to_string(),
                        }) {
                            let _ = tx.send(err);
                        }
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    state.hub.remove_client(&device_id, &client_id);
    outgoing.abort();
}

fn effort_as_str(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off => "off",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High => "high",
        ThinkingLevel::Xhigh => "xhigh",
    }
}

fn extract_user_id_from_query(token: &str, secret: &str) -> anyhow::Result<String> {
    crate::auth::verify_jwt(token, secret)
}
