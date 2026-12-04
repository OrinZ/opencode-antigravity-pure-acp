import { spawnSync } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const root = path.resolve(__dirname, "..")
const testsDir = path.join(root, "tests")

function collectTestFiles(dir) {
  if (!fs.existsSync(dir)) return []
  const found = []
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      found.push(...collectTestFiles(fullPath))
    } else if (entry.isFile() && entry.name.endsWith(".test.ts")) {
      found.push(fullPath)
    }
  }
  return found.sort()
}

function getNodeFlags(version) {
  const [majorStr, minorStr] = version.split(".")
  const major = Number(majorStr)
  const minor = Number(minorStr)
  if (major < 22 || (major === 22 && minor < 6)) {
    console.error(`Node.js >= 22.6.0 is required to run TypeScript tests directly (found ${version}).`)
    process.exit(1)
  }
  if ((major === 22 && minor < 18) || (major === 23 && minor < 6)) {
    return ["--experimental-strip-types"]
  }
  return []
}

const files = collectTestFiles(testsDir)
if (files.length === 0) {
  console.error(`No *.test.ts files found under ${testsDir}`)
  process.exit(1)
}

const flags = getNodeFlags(process.versions.node)
const result = spawnSync(process.execPath, [...flags, "--test", ...files], {
  cwd: root,
  stdio: "inherit",
})

if (result.error) {
  console.error(result.error)
  process.exit(1)
}
process.exit(result.status ?? 1)
