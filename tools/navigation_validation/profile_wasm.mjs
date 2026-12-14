// Usage: node profile_wasm.mjs path/to/profile.wasm [iterations]
import { readFile } from "node:fs/promises";
import { performance } from "node:perf_hooks";

const [path, iterations = "2000"] = process.argv.slice(2);
if (!path) throw new Error("Supply the compiled profile.wasm path");
const count = Number(iterations);
if (!Number.isSafeInteger(count) || count <= 0) throw new Error("Invalid iteration count");
const { instance } = await WebAssembly.instantiate(await readFile(path), {});
console.log("operation,min_us,median_us,max_us,checksum");
for (const [name, operation, mode] of [
  ["prediction", instance.exports.profile_core, 0],
  ["constraints_10hz_gnss", instance.exports.profile_core, 1],
  ["full_solution", instance.exports.profile_output, 1],
  ["health", instance.exports.profile_output, 0],
]) {
  operation(count, mode);
  const times = [];
  let checksum;
  for (let run = 0; run < 5; run += 1) {
    const start = performance.now();
    checksum = operation(count, mode);
    times.push((performance.now() - start) * 1000 / count);
  }
  if (!Number.isFinite(checksum)) throw new Error(`${name} returned a non-finite result`);
  times.sort((a, b) => a - b);
  console.log(`${name},${times[0].toFixed(6)},${times[2].toFixed(6)},${times[4].toFixed(6)},${checksum}`);
}
