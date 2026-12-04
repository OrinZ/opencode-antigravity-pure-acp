import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { fileURLToPath } from "node:url"

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const root = path.resolve(__dirname, "..")
const LEGACY_ROOT_FILES = ["index.ts", "acp-client.ts", "bridge.ts"]

function defaultDestination() {
  const override = process.env.OPENCODE_LOCAL_PLUGIN_DIR?.trim()
  if (override) return path.resolve(override)
  const configHome = process.env.XDG_CONFIG_HOME?.trim() || path.join(os.homedir(), ".config")
  return path.join(configHome, "opencode", "local-plugins", "antigravity-acp")
}

function parseArgs(argv) {
  let dest
  let dryRun = false
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]
    if (arg === "--dry-run") {
      dryRun = true
    } else if (arg === "--dest") {
      const next = argv[++i]
      if (!next) throw new Error("--dest requires a directory path")
      dest = path.resolve(next)
    } else if (arg.startsWith("--dest=")) {
      const value = arg.slice("--dest=".length)
      if (!value) throw new Error("--dest requires a directory path")
      dest = path.resolve(value)
    } else if (arg === "-h" || arg === "--help") {
      console.log("Usage: node scripts/deploy-local.mjs [--dest <dir>] [--dry-run]")
      process.exit(0)
    } else {
      throw new Error(`Unknown argument: ${arg}`)
    }
  }
  return { dest: dest ?? defaultDestination(), dryRun }
}

const { dest, dryRun } = parseArgs(process.argv.slice(2))
const srcDir = path.join(root, "src")
const destSrcDir = path.join(dest, "src")

const tsFiles = fs
  .readdirSync(srcDir, { withFileTypes: true })
  .filter((entry) => entry.isFile() && entry.name.endsWith(".ts"))
  .map((entry) => entry.name)
  .sort()

if (tsFiles.length === 0) {
  console.error(`No .ts files found in ${srcDir}`)
  process.exit(1)
}

const assetFiles = ["antigravity.svg"].map((file) => ({
  from: path.join(root, "assets", file),
  to: path.join(dest, "assets", file),
  label: path.join("assets", file),
}))

const copies = [
  ...tsFiles.map((file) => ({
    from: path.join(srcDir, file),
    to: path.join(destSrcDir, file),
    label: path.join("src", file),
  })),
  ...assetFiles,
  // Copy package.json last so OpenCode's 100ms reload sees updated src/*.ts first.
  {
    from: path.join(root, "package.json"),
    to: path.join(dest, "package.json"),
    label: "package.json",
  },
]

const legacyToRemove = LEGACY_ROOT_FILES.map((file) => ({
  path: path.join(dest, file),
  label: file,
})).filter((item) => fs.existsSync(item.path))

console.log(`${dryRun ? "[dry-run] " : ""}Deploying local plugin to: ${dest}`)
for (const item of copies) {
  console.log(`  ${dryRun ? "would copy" : "copy"} ${item.label} -> ${item.to}`)
  if (!dryRun) {
    fs.mkdirSync(path.dirname(item.to), { recursive: true })
    fs.copyFileSync(item.from, item.to)
  }
}

for (const legacy of legacyToRemove) {
  console.log(`  ${dryRun ? "would remove legacy" : "remove legacy"} ${legacy.path}`)
  if (!dryRun) {
    fs.rmSync(legacy.path, { force: true })
  }
}

console.log(
  dryRun
    ? `[dry-run] Planned ${copies.length} copy operation(s) and ${legacyToRemove.length} legacy cleanup(s).`
    : `Deployed ${copies.length} file(s)${legacyToRemove.length ? `, removed ${legacyToRemove.length} legacy root file(s)` : ""}. OpenCode hot-reloads changed plugin files within ~100ms.`,
)
