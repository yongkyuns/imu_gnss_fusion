import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SCRIPT = path.join(ROOT, "scripts/write_pages_config.mjs");
const PUBLIC_TOKEN = "pk.test_payload.test_signature";
const STORAGE_KEY = "imu_gnss_fusion.mapbox_token";
const index = await readFile(path.join(ROOT, "web/index.html"), "utf8");
const helperStart = index.indexOf("      const mapboxTokenStorageKey");
const helperEnd = index.indexOf("      window.__imuGnssFusionInitialTheme");
assert.ok(helperStart >= 0 && helperEnd > helperStart, "browser provider helpers are present");
const browserProviderHelpers = index.slice(helperStart, helperEnd);

function browserProvider({ storage = new Map(), query = "", configured = PUBLIC_TOKEN } = {}) {
  const window = {
    location: { search: query },
    IMU_GNSS_FUSION_CONFIG: { mapboxToken: configured },
    localStorage: {
      getItem: (key) => storage.get(key) ?? null,
      setItem: (key, value) => storage.set(key, value),
    },
  };
  vm.runInNewContext(browserProviderHelpers, { window, URLSearchParams });
  return { window, storage };
}

async function generatedConfig(token, initial = {}) {
  const siteDir = await mkdtemp(path.join(os.tmpdir(), "imu-gnss-pages-config-"));
  try {
    const run = spawnSync(process.execPath, [SCRIPT, "--site-dir", siteDir], {
      env: { ...process.env, MAPBOX_PUBLIC_TOKEN: token },
      encoding: "utf8",
    });
    if (token.trim()) {
      assert.equal(`${run.stdout}${run.stderr}`.includes(token.trim()), false, "configuration output must not disclose tokens");
    }
    let script;
    try {
      script = await readFile(path.join(siteDir, "config.js"), "utf8");
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
    }
    const context = { window: { IMU_GNSS_FUSION_CONFIG: initial } };
    if (script) vm.runInNewContext(script, context);
    return { run, script, config: context.window.IMU_GNSS_FUSION_CONFIG };
  } finally {
    await rm(siteDir, { recursive: true, force: true });
  }
}

test("public demo token is injected without overriding theme or explicit host config", async () => {
  const { run, config } = await generatedConfig(` ${PUBLIC_TOKEN} `, { theme: "light" });
  assert.equal(run.status, 0);
  assert.equal(config.mapboxToken, PUBLIC_TOKEN);
  assert.equal(config.theme, "light");
  const overridden = await generatedConfig(PUBLIC_TOKEN, { mapboxToken: "pk.host_config.test_signature" });
  assert.equal(overridden.config.mapboxToken, "pk.host_config.test_signature");
});

test("unconfigured clones keep the existing provider and theme defaults", async () => {
  const { run, config } = await generatedConfig("");
  assert.equal(run.status, 0);
  assert.equal(Object.keys(config).length, 0);
});

test("secret and malformed tokens fail before writing a public file and are never logged", async () => {
  for (const token of ["sk.test_payload.test_signature", "tk.test_payload.test_signature", "pk.incomplete", "pk.payload.signature\nextra"]) {
    const { run, script } = await generatedConfig(token);
    assert.notEqual(run.status, 0);
    assert.equal(script, undefined);
    assert.match(run.stderr, /public pk token/);
  }
});

test("saved Mapbox override and explicit OpenStreetMap choice survive reload ahead of demo config", () => {
  const { window, storage } = browserProvider();
  assert.equal(window.__imuGnssFusionInitialMapboxToken(), PUBLIC_TOKEN);
  const override = "pk.local_override.test_signature";
  window.__imuGnssFusionRememberMapboxToken(override);
  const reloaded = browserProvider({ storage }).window;
  assert.equal(reloaded.__imuGnssFusionInitialMapboxToken(), override);
  reloaded.__imuGnssFusionRememberMapboxToken("");
  assert.equal(browserProvider({ storage }).window.__imuGnssFusionInitialMapboxToken(), "");
  assert.equal(browserProvider({ storage, query: `?mapbox_token=${PUBLIC_TOKEN}` }).window.__imuGnssFusionInitialMapboxToken(), PUBLIC_TOKEN);
  storage.set(STORAGE_KEY, override);
  assert.equal(browserProvider({ storage, query: "?mapbox_token=" }).window.__imuGnssFusionInitialMapboxToken(), "");
});

test("browser startup and token entry reject secret tokens without replacing a valid saved provider", () => {
  const secret = "sk.test_payload.test_signature";
  assert.equal(browserProvider({ configured: secret }).window.__imuGnssFusionInitialMapboxToken(), "");
  assert.equal(browserProvider({ query: `?mapbox_token=${secret}` }).window.__imuGnssFusionInitialMapboxToken(), "");
  assert.equal(browserProvider({ storage: new Map([[STORAGE_KEY, secret]]) }).window.__imuGnssFusionInitialMapboxToken(), "");
  const { window, storage } = browserProvider({ storage: new Map([[STORAGE_KEY, PUBLIC_TOKEN]]) });
  window.__imuGnssFusionRememberMapboxToken(secret);
  assert.equal(storage.get(STORAGE_KEY), PUBLIC_TOKEN);
  assert.equal(browserProvider({ storage }).window.__imuGnssFusionInitialMapboxToken(), PUBLIC_TOKEN);
});
