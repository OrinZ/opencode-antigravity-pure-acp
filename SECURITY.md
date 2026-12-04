# Security Policy

## Scope

This policy covers the plugin code in this repository. Problems in `agy` itself, or in OpenCode, belong in their own trackers.

## Supported Versions

Only the latest commit on `main` receives security fixes.

## Reporting a Vulnerability

Report privately through [GitHub private vulnerability reporting](https://github.com/OrinZ/opencode-antigravity-pure-acp/security/advisories/new). Do not open a public issue for a security problem.

Include, where relevant:

- OpenCode, OpenChamber, `agy`, and Node versions.
- The selected model and thinking level.
- Impact and reproduction steps.

Do not include:

- `agy` session IDs or full debug logs.
- Absolute personal file paths or hostnames.
- API keys, OAuth tokens, or other credentials.

## Authentication

The plugin never reads, stores, or transmits authentication tokens. It spawns the unmodified `agy` binary and sends the official ACP `authenticate` request with `methodId: "oauth-personal"`, so `agy` uses the login already present on your machine. It also removes `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `GOOGLE_APPLICATION_CREDENTIALS` from the child process environment to prevent colliding API-key authentication.

## Disclosure

Reports are acknowledged as soon as practical. Fixes land on `main`, and the reporter is credited unless they ask otherwise.
