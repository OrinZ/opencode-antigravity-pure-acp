import { describe, it } from "node:test"
import assert from "node:assert/strict"
import { mkdtemp, rm, writeFile } from "node:fs/promises"
import http from "node:http"
import os from "node:os"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { installOpenChamberProviderLogo } from "../src/openchamber-icon.ts"

const ICON = fileURLToPath(new URL("../assets/antigravity.svg", import.meta.url))

type Captured = { method?: string; url?: string; auth?: string; body: string }

async function withServer(run: (port: number, requests: Captured[]) => Promise<void>) {
  const requests: Captured[] = []
  const server = http.createServer((req, res) => {
    let body = ""
    req.on("data", (chunk) => (body += chunk))
    req.on("end", () => {
      requests.push({ method: req.method, url: req.url, auth: req.headers.authorization, body })
      res.writeHead(200, { "Content-Type": "application/json" })
      res.end("{}")
    })
  })
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve))
  const port = (server.address() as { port: number }).port
  try {
    await run(port, requests)
  } finally {
    server.closeAllConnections()
    server.close()
  }
}

async function withDataDir(settings: unknown | null, run: () => Promise<void>) {
  const dir = await mkdtemp(path.join(os.tmpdir(), "agy-icon-test-"))
  const previous = process.env.OPENCHAMBER_DATA_DIR
  if (settings !== null) await writeFile(path.join(dir, "settings.json"), JSON.stringify(settings))
  process.env.OPENCHAMBER_DATA_DIR = dir
  try {
    await run()
  } finally {
    if (previous === undefined) delete process.env.OPENCHAMBER_DATA_DIR
    else process.env.OPENCHAMBER_DATA_DIR = previous
    await rm(dir, { recursive: true, force: true })
  }
}

describe("installOpenChamberProviderLogo", () => {
  it("uploads the bundled mark to OpenChamber's local API", async () => {
    await withServer(async (port, requests) => {
      await withDataDir(
        { desktopLocalPort: port, desktopLocalClientToken: "token-1", customProviderLogos: {} },
        async () => {
          await installOpenChamberProviderLogo("antigravity-acp", ICON)
        },
      )

      assert.equal(requests.length, 1)
      assert.equal(requests[0].method, "PUT")
      assert.equal(requests[0].url, "/api/provider/antigravity-acp/logo")
      assert.equal(requests[0].auth, "Bearer token-1")
      const { dataUrl } = JSON.parse(requests[0].body)
      assert.ok(dataUrl.startsWith("data:image/svg+xml;base64,"))
      assert.match(Buffer.from(dataUrl.slice("data:image/svg+xml;base64,".length), "base64").toString(), /<svg/)
    })
  })

  it("leaves an existing logo alone", async () => {
    await withServer(async (port, requests) => {
      await withDataDir(
        {
          desktopLocalPort: port,
          customProviderLogos: { "antigravity-acp": { mime: "image/svg+xml" } },
        },
        async () => {
          await installOpenChamberProviderLogo("antigravity-acp", ICON)
        },
      )
      assert.equal(requests.length, 0)
    })
  })

  it("does nothing when OpenChamber is absent or the install is disabled", async () => {
    await withServer(async (port, requests) => {
      await withDataDir(null, async () => {
        await installOpenChamberProviderLogo("antigravity-acp", ICON)
      })

      const previous = process.env.ANTIGRAVITY_ACP_OPENCHAMBER_ICON
      await withDataDir({ desktopLocalPort: port }, async () => {
        process.env.ANTIGRAVITY_ACP_OPENCHAMBER_ICON = "0"
        try {
          await installOpenChamberProviderLogo("antigravity-acp", ICON)
        } finally {
          if (previous === undefined) delete process.env.ANTIGRAVITY_ACP_OPENCHAMBER_ICON
          else process.env.ANTIGRAVITY_ACP_OPENCHAMBER_ICON = previous
        }
      })
      assert.equal(requests.length, 0)
    })
  })
})
