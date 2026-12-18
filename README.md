# opencode-antigravity-pure-acp

A minimal, zero-dependency **Pure ACP** provider plugin for **OpenCode V2** (works in OpenCode CLI/TUI, OpenCode Desktop, and OpenChamber) that exposes your locally installed Google Antigravity CLI (`agy acp`) models without outer-harness prompt or tool injection.

## Design & Compliance Boundary

This plugin is built as a thin UI passthrough over Google's unmodified local `agy` binary via the official Agent Client Protocol (ACP) over stdio JSON-RPC:

- **Unmodified binary, official protocol:** Spawns stock `agy acp --stdio --process-per-session` and authenticates via official ACP `authenticate` (`oauth-personal`), scrubbing colliding API-key environment variables (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`) on spawn.
- **Pure ACP (`mcpServers: []`):** Always passes `mcpServers: []`. No loopback MCP tool relay (`mcp_oc_*`), no `--ide-mcp-port`. Antigravity runs its own native agent loop, system prompt, workspace rules, MCP servers, and built-in tools.
- **No outer system-prompt or tool injection:** Uses OpenCode's provider-scoped `session.hook("context", ..., { providerID: "antigravity-acp" })` to clear OpenCode's `input.system` and `input.tools`. Non-Antigravity sessions never run any hook from this plugin.
- **Conversation context continuity (deliberate user-prompt prefix):** To support `/btw`, forked sessions, and mid-thread provider switching without injecting outer system prompts or tools, the plugin prepends a bounded `<prior_conversation>` transcript once on fresh/unseeded ACP sessions (including `session/resume` fallbacks) and an append-only `<intervening_conversation>` delta when returning to an existing ACP session after turns on another provider (tracked by persisted OpenCode user message ID, without resetting `acpSessionId`). Both prefixes strip `system` messages and reasoning, replace attachment payloads with labels, length-cap tool inputs/outputs, and scale their character budget from the active model's discovered `contextLimit` (~20% of token window, clamped to `32K–400K` chars, defaulting to `100K`).
- **Permission gating (`mode: "default"` & OpenCode V2 parity):** Never passes `--dangerously-skip-permissions` or forces `mode: "auto"`. Every `session/request_permission` request from `agy acp` is mapped onto OpenCode's native permission actions (`read`, `edit`, `shell`, `external_directory`, `grep`, `glob`, `webfetch`, `websearch`) via `ctx.permission.assert(...)`, honoring `opencode.jsonc` rules, built-in and custom agents, managed policies, and shared **Always Allow** grants (always replying `allow_once` / `reject_once` to `agy`). OpenCode's `plan` agent syncs `agy acp` to official `mode: "plan"` and blocks `switch_mode`, while non-plan agents remain in `mode: "default"`. Within this Pure-ACP / ToS boundary, OpenCode governs every permission prompt `agy acp` emits; operations `agy` auto-approves internally or blocks under `~/.gemini/antigravity-cli/settings.json` and its terminal sandbox remain governed by `agy`.
- **Interactive questions (`ask_question` via ACP `elicitation/create` + `session.form`):** Because `initialize` advertises `clientCapabilities.elicitation.form`, `agy acp` sends structured ACP `elicitation/create` (`mode: "form"`) requests directly within the active `session/prompt` turn. The bridge gates them via `action: "question"` when `permission.assert` is available, presents them in OpenCode's `session.form` UI, and returns structured `{ action: "accept", content }` answers without duplicating multi-question replies (or sends `session/cancel` if dismissed/superseded, with graceful fallback if forms are unavailable or on older `agy` versions).
- **Fail-fast quota cooldown:** Quota/permission failures halt the turn immediately and set a persisted 60-second cooldown with zero automatic retries.

> **ToS Note:** Using consumer OAuth sessions through third-party UIs carries nonzero automated-detection risk depending on platform Terms of Service enforcement. This plugin never extracts OAuth tokens or spoofs private endpoints, and strictly delegates execution to unmodified `agy acp`.

### Antigravity `settings.json` & Permission Precedence

Because this plugin runs unmodified `agy acp` with `mcpServers: []`, Antigravity evaluates `~/.gemini/antigravity-cli/settings.json` *before* emitting `session/request_permission`. OpenCode only evaluates and gates tool calls that `agy` delegates to the ACP client:

- **Non-workspace access & trusted workspaces:** Setting `"allowNonWorkspaceAccess": true` or trusting a broad folder (such as your home directory) in `"trustedWorkspaces"` causes `agy` to auto-approve non-workspace reads/edits internally before OpenCode's `external_directory` rules can run.
- **Workspace reads (`.env` files):** Under `agy`'s default `"toolPermission": "request-review"`, workspace `read_file` calls—including un-gitignored `.env` files—are auto-allowed internally by `agy`. To delegate those reads to OpenCode, add explicit `"ask"` rules (for example, `"read_file(.env)"`, `"read_file(.env.*)"`) or set `"toolPermission": "strict"` in `~/.gemini/antigravity-cli/settings.json`.
- **Underlying `agy` guardrails:** `agy`'s own `"deny"` rules and terminal sandbox remain enforced underneath OpenCode even when OpenCode allows an action.

## How This Differs From `system1970/opencode-antigravity-acp`

[`system1970/opencode-antigravity-acp`](https://github.com/system1970/opencode-antigravity-acp) is an existing community plugin in this space. **`opencode-antigravity-pure-acp` is a clean-room alternative, not a fork**, focused on strict isolation and minimal surface area:

| Aspect | `opencode-antigravity-pure-acp` | `system1970/opencode-antigravity-acp` |
| --- | --- | --- |
| **Agent loop / Tools** | Pure ACP (`mcpServers: []`, Antigravity native tools only) | Includes OpenCode MCP tool relay & Code Mode integration |
| **SDK / Dependencies** | `@opencode/plugin` Promise API, **0 runtime dependencies** | `@opencode/plugin/effect` + external `effect` dependency |
| **Hook Isolation** | Strictly provider-scoped (`{ providerID: "antigravity-acp" }`) | Uses global context hooks across sessions |
| **Default Permissions** | `mode: "default"` / `"plan"` synced with native OpenCode permissions (`read`, `edit`, `shell`, `external_directory`, etc.) | Defaults to `mode: "auto"` |
| **Desktop GUI Extras** | None (server-only plugin) | Includes Desktop GUI popover |
| **Windows CLI Lookup** | Probes `%LOCALAPPDATA%\agy\bin` and `%LOCALAPPDATA%\Programs\Antigravity\bin` | Probes `%LOCALAPPDATA%\Programs\Antigravity\bin` |

> **Do not load both plugins at once:** Both register the `antigravity-acp` provider ID. Remove or disable one before enabling the other in `opencode.jsonc`.

## Prerequisites

1. **Google Antigravity CLI (`agy`)** installed and signed in:
   ```sh
   agy --version
   agy acp --login
   ```
2. **OpenCode V2** (or **OpenChamber** bundling OpenCode V2 server with native TypeScript execution).
3. **Node.js >= 22.6.0** (only needed if running the test, typecheck, or deploy scripts directly).

## Installation (Local Clone)

OpenCode V2 loads directory plugins natively from `.ts` exports with no build step:

1. Clone this repository to a workspace directory (outside `~/.config/opencode/plugins/` so it isn't scanned twice):
   ```sh
   git clone https://github.com/OrinZ/opencode-antigravity-pure-acp.git
   ```
2. Add the cloned directory path to `"plugins"` in `~/.config/opencode/opencode.jsonc` (legacy `"plugin"` also works):
   ```jsonc
   {
     "$schema": "https://opencode.ai/config.json",
     "plugins": [
       "/absolute/path/to/opencode-antigravity-pure-acp"
     ]
   }
   ```
   On Windows, use forward slashes in JSON paths (for example, `"C:/Users/<you>/Repos/opencode-antigravity-pure-acp"` or your deployed `local-plugins/antigravity-acp` path).
3. Select **Antigravity (ACP)** from OpenCode's model picker. Models and thinking-level variants are discovered live from `agy acp` and cached for 6 hours.

Optional environment variable:
- `AGY_BIN`: explicit path to the `agy` / `agy.exe` executable if it isn't on `PATH` or in the standard install directories.

## Provider Icon

OpenChamber shows the official Antigravity icon automatically. To disable, set `ANTIGRAVITY_ACP_OPENCHAMBER_ICON=0`. If OpenChamber was closed when the plugin first loaded, upload [`assets/antigravity.svg`](./assets/antigravity.svg) once under **Settings → Providers → Antigravity (ACP) → Logo**.

OpenCode Desktop shows its generic provider icon for this provider instead, due to limitations there with setting custom logos.

## Local Development Workflow

If you develop this plugin while using Antigravity inside OpenCode/OpenChamber, keep your live plugin in a separate directory (for example `~/.config/opencode/local-plugins/antigravity-acp`) and deploy intentionally:

```sh
# Run zero-dependency unit tests
npm test

# Typecheck (requires devDependencies installed via npm install)
npm install
npm run typecheck

# Preview local plugin deployment without writing files
node scripts/deploy-local.mjs --dry-run

# Sync src/*.ts and package.json to ~/.config/opencode/local-plugins/antigravity-acp
# (Wait until an Antigravity turn finishes before running — OpenCode reloads within ~100ms.)
npm run deploy:local
```

> **Hot-reload warning:** OpenCode watches `package.json` and imported `.ts` files in the active plugin directory and reloads within ~100ms, calling `disposeAll()` and terminating active `agy` subprocesses. Run `npm run deploy:local` only when no Antigravity turn is actively streaming.

## Known Limitations & Roadmap

Current audited backlog items tracked for incremental improvement:

- **Deny-with-feedback:** Plain Deny stops the turn cleanly, while OpenCode's Deny-with-feedback (`Permission.CorrectedError`) does not yet loop user feedback back into the same `acpSessionId`.
- **Quota circuit-breaker false positives:** Normal assistant prose that quotes upstream quota/HTTP error strings can trip the regex circuit breaker.
- **Minimal inline diff rendering:** Tool diffs currently surface concise status lines rather than rich structured OpenCode diff metadata.
- **Idle worker reaper:** Long-idle `agy` session processes remain warm until session deletion or plugin unload.
- **`/compact` & explicit reverts:** Cross-model threads and fresh forked/`/btw` sessions are handled via bounded `<prior_conversation>` seeding and append-only `<intervening_conversation>` catch-up, while OpenCode's `/compact` and explicit session reverts are not yet synchronized into an active `agy` session (reverts safely skip delta catch-up if the anchor message disappears, and `/compact` does not rewrite `agy`'s internal transcript).

## Uninstall / Rollback

1. Remove the plugin path entry from `~/.config/opencode/opencode.jsonc`.
2. Delete the local plugin copy directory (if using `~/.config/opencode/local-plugins/antigravity-acp`).

## Security

Report vulnerabilities privately through GitHub's private vulnerability reporting; see [SECURITY.md](./SECURITY.md). Do not open a public issue for a security problem.

## License

[MIT](./LICENSE)
