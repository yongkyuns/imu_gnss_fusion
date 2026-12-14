#!/usr/bin/env python3
"""Build matched host fixtures and alternate baseline/new cadence CPU timings."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tarfile
import tomllib


def output(command: list[str], cwd: Path | None = None) -> str:
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="1e168337d8c7dd6dd159ec31a7646acde11a01c7")
    parser.add_argument("--out", type=Path, default=Path("target/pseudo-cadence-profile"))
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.count <= 0 or args.count % 10 or args.repeats <= 0:
        parser.error("count must be a positive multiple of ten; repeats must be positive")
    if args.cpu not in os.sched_getaffinity(0):
        parser.error(f"CPU {args.cpu} is outside the available affinity mask")

    repo = Path(__file__).resolve().parents[3]
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    baseline = output(["git", "rev-parse", "--verify", "--end-of-options", args.baseline + "^{commit}"], repo)
    snapshot = destination / "snapshots" / baseline
    snapshot.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(["git", "archive", baseline, "sensor_fusion"], cwd=repo)
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        source.extractall(snapshot, filter="data")

    sdk = tomllib.loads((repo / "sensor_fusion/Cargo.toml").read_text())["dependencies"]["stack-algebra"]
    old_sdk = tomllib.loads((snapshot / "sensor_fusion/Cargo.toml").read_text())["dependencies"]["stack-algebra"]
    if (sdk["git"], sdk["rev"]) != (old_sdk["git"], old_sdk["rev"]):
        raise SystemExit("The comparison requires the same algebra revision in both filters")
    metadata = {
        "baseline": baseline,
        "candidate_base": output(["git", "rev-parse", "HEAD"], repo),
        "candidate_has_uncommitted_changes": bool(output(["git", "status", "--porcelain", "--", "sensor_fusion"], repo)),
        "sdk": sdk["rev"],
        "rustc": output(["rustc", "--version", "--verbose"]),
        "cargo": output(["cargo", "--version"]),
        "cpu": args.cpu,
        "count": args.count,
        "repeats": args.repeats,
        "build_profile": "release; std math; one build job; separate target directories",
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "cargo_encoded_rustflags": os.environ.get("CARGO_ENCODED_RUSTFLAGS", ""),
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    binaries: dict[str, Path] = {}
    for label, library in [("old", snapshot / "sensor_fusion"), ("new", repo / "sensor_fusion")]:
        harness = destination / label
        (harness / "src").mkdir(parents=True, exist_ok=True)
        manifest = f'''[package]
name = "navigation-integrated-profile"
version = "0.1.0"
edition = "2024"
[workspace]
[features]
cadence = []
[dependencies]
sensor_fusion = {{ path = {json.dumps(str(library))} }}
stack-algebra = {{ git = {json.dumps(sdk["git"])}, rev = {json.dumps(sdk["rev"])}, default-features = false, features = ["std", "robotics"] }}
'''
        (harness / "Cargo.toml").write_text(manifest)
        shutil.copyfile(Path(__file__).with_name("pseudo_cadence_profile.rs"), harness / "src/main.rs")
        command = ["cargo", "build", "--manifest-path", str(harness / "Cargo.toml"), "--release", "-j", "1"]
        if label == "new":
            command += ["--features", "cadence"]
        environment = os.environ.copy()
        environment["CARGO_TARGET_DIR"] = str(harness / "target")
        subprocess.run(command, env=environment, check=True)
        binaries[label] = harness / "target/release/navigation-integrated-profile"

    with (destination / "object-sizes.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["variant", "type", "bytes"])
        for label, binary in binaries.items():
            for row in csv.reader(output([str(binary), "sizes"]).splitlines()[1:]):
                writer.writerow([label] + row)

    variants = [("baseline", binaries["old"], 1), ("new_stride1", binaries["new"], 1), ("new_stride10", binaries["new"], 10)]
    rows = []
    with (destination / "integrated-default-paired.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["variant", "repeat", "mode", "turn", "gnss_phase", "stride", "raw_steps", "cpu_us_per_step", "wall_us_per_step", "accepted_rows", "timing_rejected"])
        for mode in ["core", "facade"]:
            for turn in ["false", "true"]:
                for phase in [0, 5]:
                    for repeat in range(args.repeats):
                        for label, binary, stride in (variants if repeat % 2 == 0 else variants[::-1]):
                            command = [str(binary), mode, turn, str(phase), str(stride), str(args.count)]
                            result = subprocess.run(command, capture_output=True, text=True, check=True, preexec_fn=lambda: os.sched_setaffinity(0, {args.cpu}))
                            values = result.stdout.strip().split(",")
                            expected = [mode, turn, str(phase), str(stride), str(args.count)]
                            expected_accepted = 4 * (args.count // stride) + 6 * (args.count // 10)
                            if (len(values) != 9 or values[:5] != expected
                                    or values[7:] != [str(expected_accepted), "0"]):
                                raise SystemExit(f"Unexpected observation work for {label}: {result.stdout.strip()}")
                            row = [label, repeat] + values
                            writer.writerow(row)
                            file.flush()
                            rows.append(row)
                    print(mode, turn, phase, flush=True)
    summary: dict[tuple[str, ...], dict[str, list[float]]] = {}
    for row in rows:
        summary.setdefault(tuple(row[2:5]), {}).setdefault(row[0], []).append(float(row[7]))
    for case, values in summary.items():
        medians = {label: statistics.median(samples) for label, samples in values.items()}
        print(case, medians)


if __name__ == "__main__":
    main()
