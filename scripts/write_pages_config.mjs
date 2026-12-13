#!/usr/bin/env node

import { writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

async function main() {
  const args = process.argv.slice(2);
  if (args.length !== 2 || args[0] !== "--site-dir") {
    throw new Error("Usage: node scripts/write_pages_config.mjs --site-dir <staged-site>");
  }
  const siteDir = path.resolve(args[1]);
  if (siteDir === path.join(ROOT, "web")) {
    throw new Error("Write deployment config to a staged artifact, not web/ source files.");
  }

  const token = (process.env.MAPBOX_PUBLIC_TOKEN || "").trim();
  if (token && !/^pk\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/.test(token)) {
    throw new Error("MAPBOX_PUBLIC_TOKEN must be a public pk token; secret or malformed tokens are not published.");
  }
  const config = token ? { mapboxToken: token } : {};
  const script = "// Generated public deployment defaults.\n"
    + `window.IMU_GNSS_FUSION_CONFIG = { ...${JSON.stringify(config)}, ...(window.IMU_GNSS_FUSION_CONFIG || {}) };\n`;
  await writeFile(path.join(siteDir, "config.js"), script, "utf8");
  console.log(token ? "Public Mapbox deployment config written." : "No public Mapbox token configured; OpenStreetMap fallback retained.");
}

main().catch((error) => {
  // Never include token values in output, including validation failures.
  console.error(error.message);
  process.exitCode = 1;
});
