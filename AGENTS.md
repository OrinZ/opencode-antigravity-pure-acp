# Repository Guidelines for Agents

## Architecture & Pure-ACP Invariants

- **Pure ACP passthrough:** Keep `mcpServers: []` in `session/new` and `session/resume`. Never add loopback MCP relays, `--ide-mcp-port`, outer system prompts, or outer tool schemas.
- **Provider-scoped isolation:** Register `session.hook("context" | "model.request" | "title", ..., { providerID: ACP_PROVIDER_ID })` and `aisdk.hook(..., { providerID: ACP_PROVIDER_ID })` strictly scoped to `antigravity-acp`. Non-Antigravity sessions must never execute plugin hooks or have their messages mutated.
- **Permission mode:** Always run `agy acp` in default mode (`mode: "default"`) and gate `session/request_permission` through `ctx.permission.assert(...)`.
- **Zero runtime dependencies:** Do not add runtime `"dependencies"` to `package.json`. OpenCode provides `@opencode/plugin` at runtime; use only Node.js built-ins.
- **Node native TypeScript stripping compatibility:** All `.ts` files under `src/` and `tests/` must stay compatible with Node's type stripping (`erasableSyntaxOnly`, `verbatimModuleSyntax`, `.ts` relative import extensions). Do not use TypeScript enums, namespaces, or constructor parameter properties.

## Hot-Reload Caution

- Do **not** modify `~/.config/opencode/local-plugins/antigravity-acp` or run `npm run deploy:local` (without `--dry-run` or `--dest <temp>`) from inside an active Antigravity session. OpenCode debounces plugin file changes at ~100ms, reloads the plugin, calls `bridge.disposeAll()`, and kills the active `agy` process mid-turn.
- Never copy/emit literal upstream quota or HTTP error regex strings from `src/bridge.ts` (`QUOTA_PATTERN`) in chat messages while the plugin is active, as it will trip the response-stream circuit breaker.

## Verification

Before committing or deploying changes:

```sh
npm test
npm run typecheck
node scripts/deploy-local.mjs --dry-run
```
