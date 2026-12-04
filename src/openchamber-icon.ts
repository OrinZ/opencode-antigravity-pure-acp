import { readFile } from "node:fs/promises"
import os from "node:os"
import path from "node:path"

const ICON_DISABLE_ENV = "ANTIGRAVITY_ACP_OPENCHAMBER_ICON"

/**
 * Install the bundled mark into OpenChamber's provider logo store. OpenChamber
 * starts the OpenCode server that hosts this plugin, so its local API is normally
 * available here. This is best-effort: OpenCode-only users are unaffected.
 */
export async function installOpenChamberProviderLogo(providerId: string, iconPath: string): Promise<void> {
  if (process.env[ICON_DISABLE_ENV] === "0") return

  const dataDir =
    process.env.OPENCHAMBER_DATA_DIR?.trim() || path.join(os.homedir(), ".config", "openchamber")
  let settings: any
  try {
    settings = JSON.parse(await readFile(path.join(dataDir, "settings.json"), "utf8"))
  } catch {
    return
  }

  if (settings?.customProviderLogos?.[providerId]) return

  const port = Number(settings?.desktopLocalPort)
  if (!Number.isInteger(port) || port <= 0 || port > 65535) return

  const token =
    typeof settings?.desktopLocalClientToken === "string" ? settings.desktopLocalClientToken.trim() : ""

  try {
    const bytes = await readFile(iconPath)
    const headers: Record<string, string> = { "Content-Type": "application/json" }
    if (token) headers.Authorization = `Bearer ${token}`
    await fetch(`http://127.0.0.1:${port}/api/provider/${encodeURIComponent(providerId)}/logo`, {
      method: "PUT",
      headers,
      body: JSON.stringify({ dataUrl: `data:image/svg+xml;base64,${bytes.toString("base64")}` }),
      signal: AbortSignal.timeout(2_000),
    })
  } catch {
    // OpenChamber is not running; do nothing.
  }
}
