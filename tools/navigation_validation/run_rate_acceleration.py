#!/usr/bin/env python3
"""Run frozen angular-acceleration experiments and preserve every failure.

Physical inputs are unchanged by numerical subdivisions. Each output directory
is fresh; commands, executable/protocol hashes and exit status are retained.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=["matched", "maneuver"], required=True)
    parser.add_argument("--densities", type=float, nargs="+", required=True)
    parser.add_argument("--substeps", type=int, nargs="+", default=[2])
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--duration", type=int, required=True)
    parser.add_argument("--imu-hz", type=int, default=100)
    parser.add_argument("--truth-hz", type=int, default=4000)
    parser.add_argument("--phase", type=float, default=.0025)
    parser.add_argument("--cases", default="figure_eight,figure_eight_pitch_roll,rate_transitions")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.runs < 1 or args.workers < 1 or any(s < 1 for s in args.substeps):
        parser.error("runs, workers and subdivisions must be positive")
    binary, protocol = args.binary.resolve(strict=True), args.protocol.resolve(strict=True)
    binary_hash, protocol_hash = sha256(binary), sha256(protocol)
    methods = [(q, s) for q in args.densities for s in args.substeps]
    names = [f"jerk-{q:.12g}-substeps-{s}" for q, s in methods]
    if len(names) != len(set(names)):
        parser.error("Duplicate model/output names")

    def run(method):
        q, substeps = method
        directory = args.output.resolve() / f"jerk-{q:.12g}-substeps-{substeps}"
        directory.mkdir(parents=True, exist_ok=False)
        if args.mode == "matched":
            command = [str(binary), "--runs", str(args.runs), "--seed", str(args.seed),
                       "--duration-s", str(args.duration), "--imu-hz", str(args.imu_hz),
                       "--jerk-density", str(q), "--substeps", str(substeps),
                       "--truth-hz", str(args.truth_hz), "--gnss-phase-s", str(args.phase),
                       "--output", str(directory)]
        else:
            command = [str(binary), "--consistency-suite", "--profile-only",
                       "--consistency-cases", args.cases, "--consistency-runs", str(args.runs),
                       "--synthetic-seed", str(args.seed), "--consistency-duration-s", str(args.duration),
                       "--synthetic-imu-hz", str(args.imu_hz),
                       "--consistency-gnss-phase-s", str(args.phase),
                       "--consistency-physical-imu-noise-scale", "2",
                       "--consistency-imu-noise-scale", "2",
                       "--consistency-roll-pitch-amplitude-scale", "3",
                       "--consistency-angular-jerk-density", str(q),
                       "--consistency-rate-integration-substeps", str(substeps),
                       "--consistency-output", str(directory)]
        receipt = dict(mode=args.mode, command=command, binary_sha256=binary_hash,
                       protocol_sha256=protocol_hash, protocol=str(protocol))
        (directory / "command.json").write_text(json.dumps(receipt, indent=2) + "\n")
        started = time.monotonic()
        with (directory / "console.log").open("w") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt.update(exit_code=process.returncode, elapsed_s=time.monotonic()-started)
        report = directory / "report.json"
        receipt["report_exists"] = report.exists()
        if report.exists():
            data = json.loads(report.read_text())
            receipt["report_sha256"] = sha256(report)
            if args.mode == "maneuver":
                receipt["populations"] = [dict(scenario=case["scenario"],
                    requested=case["requested_runs"], completed=case["completed_runs"],
                    failures=case["failures"], timing_rejections=case["timing_rejections"])
                    for case in data["cases"]]
            else:
                receipt["population"] = {key: data.get(key) for key in (
                    "requested_runs", "completed_runs", "failed_runs", "timing_rejections")}
                receipt["population"]["failures"] = [dict(seed=t["seed"], failure=t["failure"])
                    for t in data["trials"] if not t["completed"]]
        (directory / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"method": directory.name, "exit_code": process.returncode,
                          "elapsed_s": receipt["elapsed_s"], "report_exists": report.exists()}), flush=True)
        return receipt

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run, methods))
    if any(r["exit_code"] or not r["report_exists"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
