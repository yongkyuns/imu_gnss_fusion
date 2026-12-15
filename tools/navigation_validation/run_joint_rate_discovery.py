"""Run paired host experiments; preserve exact commands, hashes, and failures.

The binary receives all physical settings unchanged across methods. Its own
seeded generator makes initial errors and sensor draws identical. Exit status
and the report's completed populations are separate evidence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--rates", nargs="*", type=float, default=[1e-6, 1e-4, 1e-2])
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--runs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=46001)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--imu-hz", type=int, default=100)
    parser.add_argument("--phase", type=float, default=0.0025)
    parser.add_argument("--noise-scale", type=float, default=2.0)
    parser.add_argument("--tilt-scale", type=float, default=3.0)
    parser.add_argument("--cases", default="figure_eight,figure_eight_pitch_roll")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    protocol = args.protocol.resolve(strict=True)
    output = args.output.resolve()
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    protocol_digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
    methods = [(f"joint-rate-{q:.0e}", q) for q in args.rates]
    if args.production:
        methods.insert(0, ("production", None))
    if not methods:
        parser.error("Select at least one rate density or --production")

    def run(method: tuple[str, float | None]) -> dict:
        name, density = method
        directory = output / name
        if directory.exists():
            raise FileExistsError(f"Preserve previous evidence; choose a fresh output: {directory}")
        directory.mkdir(parents=True)
        command = [str(binary), "--consistency-suite", "--profile-only",
                   "--consistency-cases", args.cases,
                   "--consistency-runs", str(args.runs), "--synthetic-seed", str(args.seed),
                   "--consistency-duration-s", str(args.duration),
                   "--synthetic-imu-hz", str(args.imu_hz),
                   "--consistency-gnss-phase-s", str(args.phase),
                   "--consistency-physical-imu-noise-scale", str(args.noise_scale),
                   "--consistency-imu-noise-scale", str(args.noise_scale),
                   "--consistency-roll-pitch-amplitude-scale", str(args.tilt_scale),
                   "--consistency-output", str(directory)]
        if density is not None:
            command.extend(["--consistency-joint-rate-density", str(density)])
        receipt = dict(command=command, binary_sha256=digest,
                       protocol_sha256=protocol_digest, protocol=str(protocol))
        (directory / "command.json").write_text(json.dumps(receipt, indent=2) + "\n")
        started = time.monotonic()
        with (directory / "console.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt.update(exit_code=result.returncode, elapsed_s=time.monotonic() - started)
        report = directory / "report.json"
        if report.exists():
            data = json.loads(report.read_text())
            receipt["completed_populations"] = [dict(
                scenario=case["scenario"], requested=case["requested_runs"],
                completed=case["completed_runs"], failures=case["failures"],
                timing_rejections=case["timing_rejections"])
                for case in data["cases"]]
        (directory / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")
        summary = dict(method=name, exit_code=result.returncode,
                       elapsed_s=receipt["elapsed_s"], report_exists=report.exists())
        print(json.dumps(summary), flush=True)
        return summary

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run, methods))
    if any(result["exit_code"] != 0 or not result["report_exists"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
