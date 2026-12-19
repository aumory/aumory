<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/lockup.svg">
    <img src="assets/logo/lockup-black.svg" alt="aumory" width="360">
  </picture>
</p>

<p align="center">Open-source AI coding agent for your terminal. Fast, lightweight, built in Rust.</p>

<p align="center"><a href="https://aumory.com">aumory.com</a> · <a href="https://aumory.com/docs.html">Docs</a> · <a href="https://github.com/aumory/aumory/releases">Releases</a></p>

- Works with many model providers: OpenAI-compatible APIs (NVIDIA NIM, OpenRouter, Groq, and more), Anthropic, and local models through Ollama.
- Reads, edits, and runs code in your project. Risky actions ask for your approval first.
- Build, Plan, and Focus modes, subagents, MCP servers, skills, memory, and prompt templates.
- Continue your session from the web or your phone by scanning a QR code.

## Install

**macOS / Linux**

```sh
curl -fsSL https://aumory.com/install | sh
```

**Windows (PowerShell)**

```powershell
irm https://aumory.com/install.ps1 | iex
```

Then open a terminal in your project and run:

```sh
aumory
```

The installer puts a single binary in `~/.aumory/bin` and adds it to your `PATH`. To install a specific version, set `AUMORY_VERSION` (for example `v0.1.0`) before running it. Prebuilt binaries are also on the [Releases](https://github.com/aumory/aumory/releases) page.

## Usage

| Key or command | Action |
|---|---|
| `/connect` | Add a model provider and API key |
| `/model`, `/effort` | Choose the model and reasoning effort |
| `Alt+M`, `/build`, `/plan`, `/focus` | Switch mode |
| `Shift+Tab` | Cycle reasoning effort |
| `@file` | Attach a file from the workspace |
| `!command` | Run a shell command and share its output with the agent |
| `/new`, `/chat`, `/fork` | Start, switch, or branch a conversation |
| `/rewind` | Go back to an earlier turn and restore changed files |
| `/compact`, `/context`, `/export` | Manage the context window and export the chat |
| `/mcp`, `/skills` | Manage MCP servers and skills |
| `/review`, `/diff`, `/status` | Review changes, show the git diff, show session status |
| `/ps`, `/stop` | List or stop background processes the agent started |
| `/copy`, `/trust`, `/hooks`, `/worktree` | Copy the last answer, trust the project, list hooks, open a worktree |
| `Ctrl+V` | Paste a screenshot from the clipboard |

Run tasks without the TUI: `aumory exec "fix the failing test" --full-auto`, `aumory -p "summarize"`,
`aumory exec --json` for JSONL events, or `aumory exec --mode rpc` for a long-lived JSON protocol.
`aumory update`, `aumory doctor` and `aumory trust` keep the install healthy.

You can also ask the agent to install things for you, for example "connect this MCP server: https://example.com/mcp, token …" or "install this skill: https://github.com/owner/repo/tree/main/skills/pdf". It connects the server first and saves it only if it answers; tokens go to the key store, not to `mcp.json`. Skills from GitHub are installed with their scripts and references. Both ask for your approval and work right away.

Settings and sessions live in `~/.codeagent/` (global) and `<project>/.codeagent/` (per project). Markdown files in `.codeagent/prompts/` become `/template-name` commands. Only install MCP servers and skills you trust.

## Build from source

Requires [Rust](https://rustup.rs) (stable).

```sh
git clone https://github.com/aumory/aumory.git
cd aumory
cargo build --release
```

This produces two binaries:

- `target/release/aumory` — the user edition, signed in with an Aumory account.
- `target/release/agent` — the developer edition. No account needed; pairing for remote control is optional.

```sh
./target/release/agent run --workspace .
```

Run the tests with `cargo test --workspace`.

## Project layout

- `agent/` — the agent engine: TUI, providers, tools, permissions, MCP, skills, and the remote bridge.
- `user-edition/` — the `aumory` binary.
- `shared/` — protocol types shared by the agent and the relay.
- `server/` — a small self-hostable relay server (Axum + SQLite) for local development.

## Releasing

Push a version tag; GitHub Actions builds every platform and publishes the release with checksums:

```sh
git tag v0.1.0
git push origin v0.1.0
```

## Acknowledgements

The terminal flow, context compaction, and steering loop draw on [Pi](https://github.com/earendil-works/pi) (MIT, Copyright 2026 Earendil Inc.). Branching and timeline rewind draw on [T3 Code](https://github.com/pingdotgg/t3code) (MIT, Copyright 2026 T3 Tools Inc.).

## License

[Apache License 2.0](LICENSE)
