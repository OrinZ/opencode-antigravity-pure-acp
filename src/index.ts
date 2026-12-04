import { fileURLToPath } from "node:url"
import { Plugin } from "@opencode/plugin"
import {
  ACP_PROVIDER_ID,
  DEFAULT_CONTEXT_LIMIT,
  DEFAULT_OUTPUT_LIMIT,
  type AcpDiscoveredModel,
} from "./acp-client.ts"
import { Bridge } from "./bridge.ts"
import { installOpenChamberProviderLogo } from "./openchamber-icon.ts"

function buildModelEntries(models: readonly AcpDiscoveredModel[], generation: string): any[] {
  return models.map((m) => ({
    id: m.id,
    modelID: m.id,
    providerID: ACP_PROVIDER_ID,
    type: "chat",
    family: m.family ?? m.id,
    name: m.name,
    package: `aisdk:${ACP_PROVIDER_ID}`,
    settings: { antigravityBridgeGeneration: generation },
    capabilities: {
      tools: true,
      input: ["text", "image"],
      output: ["text"],
    },
    variants: m.variants.map((v) => ({ id: v.id })),
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: {
      context: m.contextLimit ?? DEFAULT_CONTEXT_LIMIT,
      output: DEFAULT_OUTPUT_LIMIT,
    },
  }))
}

function deriveTitle(messages: any): string | undefined {
  if (!Array.isArray(messages)) return undefined
  for (const msg of messages) {
    if (msg?.role !== "user" || !Array.isArray(msg.content)) continue
    const text = msg.content
      .filter((p: any) => p?.type === "text" && typeof p.text === "string")
      .map((p: any) => p.text)
      .join(" ")
      .replace(/\s+/g, " ")
      .trim()
    if (!text) continue
    return text.length > 60 ? `${text.slice(0, 57)}...` : text
  }
  return undefined
}

export default Plugin.define({
  id: ACP_PROVIDER_ID,
  async setup(ctx: any) {
    const generation = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
    const fallbackCwd = ctx.location?.directory ?? process.cwd()
    const bridge = new Bridge(ctx, fallbackCwd, () => {
      void Promise.resolve(ctx.provider.reload()).catch(() => undefined)
    })

    const stale = await bridge.loadCatalog()

    await ctx.provider.transform((editor: any) => {
      if (editor.get(ACP_PROVIDER_ID as any)) editor.remove(ACP_PROVIDER_ID as any)
      editor.add({
        info: {
          id: ACP_PROVIDER_ID as any,
          name: "Antigravity (ACP)",
          activation: "enabled",
          package: `aisdk:${ACP_PROVIDER_ID}`,
        },
        models: buildModelEntries(bridge.catalog, generation),
      })
    })

    // OpenChamber hosts this OpenCode server and exposes a local logo API, so the
    // picker gets the official mark without a manual upload. Best-effort and silent.
    void installOpenChamberProviderLogo(
      ACP_PROVIDER_ID,
      fileURLToPath(new URL("../assets/antigravity.svg", import.meta.url)),
    )

    await ctx.agent.transform((editor: any) => {
      for (const agent of editor.list()) {
        editor.update(agent.id, (info: any) => {
          info.permissions.push({
            action: "antigravity.*",
            resource: "*",
            effect: "ask",
          })
        })
      }
    })

    ctx.aisdk.hook(
      "sdk",
      (input: any) => {
        input.sdk = {
          languageModel: (id: string) => bridge.createLanguageModel(id),
        }
      },
      { providerID: ACP_PROVIDER_ID as any },
    )

    ctx.aisdk.hook(
      "language",
      (input: any) => {
        const id = String(input?.model?.modelID ?? input?.model?.id ?? "")
        input.language = bridge.createLanguageModel(id)
      },
      { providerID: ACP_PROVIDER_ID as any },
    )

    // Pure ACP: no outer harness system prompt, no injected tool schemas.
    // This hook is provider-scoped and never runs on ordinary sessions.
    ctx.session.hook(
      "context",
      (input: any) => {
        input.system = []
        input.tools = {}
        if (!Array.isArray(input.messages)) return
        input.messages = input.messages.map((msg: any) => {
          if (!msg || !Array.isArray(msg.content)) return msg
          const content = msg.content.filter((part: any) => {
            if (!part || typeof part !== "object") return true
            if (part.type === "compaction" || part.type === "effort") return false
            if (part.type === "media" && part.media?.source?.type === "ref") return false
            return true
          })
          if (content.length === msg.content.length) return msg
          if (content.length === 0 && msg.role === "assistant") {
            return { ...msg, content: [{ type: "text", text: "[Prior assistant step]" }] }
          }
          return { ...msg, content }
        })
      },
      { providerID: ACP_PROVIDER_ID as any },
    )

    // Carry session identity, workspace and effort variant into doStream.
    ctx.session.hook(
      "model.request",
      (input: any) => {
        input.headers ??= {}
        input.headers["x-opencode-session-id"] = input.sessionID
        input.headers["x-opencode-agent"] = input.agent
        input.headers["x-opencode-variant"] = String(input?.model?.variant ?? input?.variant ?? "")
        input.headers["x-opencode-workspace"] = fallbackCwd
      },
      { providerID: ACP_PROVIDER_ID as any },
    )

    // Title locally instead of spending an ACP turn.
    ctx.session.hook(
      "title",
      (input: any) => {
        if (input.result) return
        const title = deriveTitle(input.messages)
        if (title) input.result = title
      },
      { providerID: ACP_PROVIDER_ID as any },
    )

    // Cold-boot model discovery must not block startup. The probe process is
    // closed and killed by discoverCatalog before this resolves.
    if (stale) void bridge.refreshCatalog()

    const eventAbort = new AbortController()
    void (async () => {
      try {
        for await (const evt of ctx.event.subscribe({
          signal: eventAbort.signal,
          types: ["session.execution.interrupted", "session.execution.failed", "session.deleted"],
        })) {
          if (bridge.disposed) break
          bridge.handleEvent(evt)
        }
      } catch {}
    })()

    console.log("[antigravity-acp] plugin loaded", { models: bridge.catalog.length, directory: fallbackCwd })

    return () => {
      eventAbort.abort()
      void bridge.disposeAll()
    }
  },
})
