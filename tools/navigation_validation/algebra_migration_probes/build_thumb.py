#!/usr/bin/env python3
"""Link the paired probes against two supplied sensor_fusion manifests."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-fixture", type=Path, help="Override the baseline entrypoint when comparing two typed API revisions")
    parser.add_argument("--migrated", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--fat-lto", action="store_true", help="Use fat LTO and one codegen unit")
    parser.add_argument("--baseline-features", default="", help="Comma-separated baseline features")
    parser.add_argument("--migrated-features", default="", help="Comma-separated migrated features")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CARGO_BUILD_JOBS="1", CARGO_INCREMENTAL="0",
        CARGO_TARGET_DIR=str((args.target_dir or output / "target").resolve()),
        CARGO_PROFILE_RELEASE_OPT_LEVEL="3",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="1" if args.fat_lto else "16",
        CARGO_PROFILE_RELEASE_LTO="fat" if args.fat_lto else "false",
        CARGO_PROFILE_RELEASE_PANIC="abort",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS="false",
        CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS="false",
        RUSTFLAGS="", CARGO_ENCODED_RUSTFLAGS="",
    )
    for label in ("baseline", "migrated"):
        manifest = getattr(args, label).resolve()
        package = tomllib.loads(manifest.read_text())["package"]["name"]
        features = [f.strip() for f in getattr(args, label + "_features").split(",") if f.strip()]
        folder = output / label
        folder.mkdir(exist_ok=True)
        fixture = (args.baseline_fixture if label == "baseline" and args.baseline_fixture
                   else Path(__file__).with_name(label + ".rs")).resolve()
        generated = folder / "Cargo.toml"
        generated.write_text(
            f'[package]\nname="{label}-fusion-thumb-probe"\n'
            'version="0.0.0"\nedition="2024"\n[workspace]\n'
            f'[[bin]]\nname="{label}-fusion-thumb-probe"\npath={json.dumps(str(fixture))}\n'
            '[dependencies.sensor_fusion]\n'
            f'package={json.dumps(package)}\npath={json.dumps(str(manifest.parent))}\n'
            f'default-features=false\nfeatures={json.dumps(features)}\n'
        )
        result = subprocess.run(
            ["cargo", "rustc", "--offline", "--manifest-path", str(generated),
             "--release", "--target", "thumbv7em-none-eabihf", "--message-format=json",
             "--", "-C", "link-arg=--entry=_start"],
            env=env, text=True, capture_output=True,
        )
        (folder / "build.jsonl").write_text(result.stdout)
        (folder / "build.stderr").write_text(result.stderr)
        print(result.stderr, end="")
        executable = None
        for line in result.stdout.splitlines():
            message = json.loads(line)
            if message.get("reason") == "compiler-message":
                print(message["message"]["rendered"], end="")
            if message.get("reason") == "compiler-artifact" and message.get("executable"):
                executable = message["executable"]
        result.check_returncode()
        if executable is None:
            raise RuntimeError("Cargo did not report the linked probe")
        binary = output / (label + ".elf")
        shutil.copy2(executable, binary)
        for tool, filename in ((["size", "-A"], "sections.txt"), (["nm", "-C"], "symbols.txt")):
            text = subprocess.check_output(tool + [str(binary)], text=True)
            (folder / filename).write_text(text)
            if filename == "sections.txt":
                print(text)


if __name__ == "__main__":
    main()
