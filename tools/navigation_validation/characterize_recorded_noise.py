#!/usr/bin/env python3
"""Raw-only quiet-window noise audit; no reference CSVs are read.

Each IMU row represents the physical mean over its preceding sample interval.
For disjoint, duration-weighted clusters with durations T_i, a white intensity Q
gives Allan variance Q/2*(1/T_i+1/T_{i+1}). This avoids treating per-sample variance
as a portable configuration value. Short quiet vehicle recordings cannot supply
a complete laboratory Allan characterization.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
DATASETS = [
    "urban-short-turn-loop-nominal-001", "urban-short-turn-loop-nominal-002",
    "urban-long-turn-loop-nominal-001", "urban-mixed-turns-nominal-001",
    "parking-lot-figure8-nominal-001", "urban-stop-go-large-mount-001",
    "mixed-road-long-drive-large-mount-001", "mixed-road-long-drive-large-mount-002",
    "covered-parking-urban-drive-gnss-outage-001",
]
AXES = ["gyro_x", "gyro_y", "gyro_z", "force_x", "force_y", "force_z"]
EARTH_RATE = 7.292115e-5


def read(directory, name):
    required = {
        "imu": ["t_s", "gx_radps", "gy_radps", "gz_radps", "ax_mps2", "ay_mps2", "az_mps2"],
        "gnss": ["t_s", "lat_deg", "lon_deg", "height_m", "vn_mps", "ve_mps", "vd_mps"],
    }[name]
    with gzip.open(directory / f"{name}.csv.gz", "rt") as source:
        header = next(csv.reader(source))
        if header[:len(required)] != required:
            raise ValueError(f"{directory.name}/{name}: unexpected raw column order")
        return np.loadtxt(source, delimiter=",")


def groups(mask):
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    return list(zip(starts, ends, strict=True))


def clusters(imu, dt, first, last, target):
    size = max(1, round(target / np.median(dt[first:last])))
    count = (last - first) // size
    if not count:
        return np.empty(0), np.empty((0, 6)), np.empty(0)
    durations = dt[first:first + count * size].reshape(count, size)
    values = imu[first:first + count * size, 1:7].reshape(count, size, 6)
    duration = durations.sum(axis=1)
    average = (durations[:, :, None] * values).sum(axis=1) / duration[:, None]
    end = imu[first:first + count * size, 0].reshape(count, size)[:, -1]
    return duration, average, end - duration / 2


def allan(imu, dt, windows, target):
    squared, kernel, stop_estimates, durations = [], [], [], []
    for first, last in windows:
        duration, average, _ = clusters(imu, dt, first, last, target)
        if len(duration) < 3:
            continue
        ds = np.diff(average, axis=0)**2
        k = 1 / duration[:-1] + 1 / duration[1:]
        squared.append(ds)
        kernel.append(k)
        durations.extend(duration)
        stop_estimates.append(ds.sum(axis=0) / k.sum())
    if not squared:
        return None
    squared, kernel = np.vstack(squared), np.concatenate(kernel)
    avar = squared.mean(axis=0) / 2
    effective_duration = 2 / kernel.mean()
    return dict(target_s=target, effective_duration_s=float(effective_duration),
                pairs=len(squared), stops=len(stop_estimates),
                allan_deviation=np.sqrt(avar).tolist(),
                white_intensity=(squared.sum(axis=0) / kernel.sum()).tolist(),
                stop_Q_quantiles=np.quantile(stop_estimates, [.1, .5, .9], axis=0).tolist())


def analyze(directory):
    imu, gnss = read(directory, "imu"), read(directory, "gnss")
    dt = np.diff(imu[:, 0], prepend=imu[0, 0])
    median_dt = float(np.median(dt[1:]))
    right = np.searchsorted(gnss[:, 0], imu[:, 0], side="right")
    left = np.clip(right - 1, 0, len(gnss) - 1)
    right = np.clip(right, 0, len(gnss) - 1)
    speed = np.linalg.norm(gnss[:, 4:7], axis=1)
    quiet = (
        (imu[:, 0] >= gnss[0, 0]) & (imu[:, 0] < gnss[-1, 0])
        & (speed[left] < .35) & (speed[right] < .35)
        & (gnss[right, 0] - gnss[left, 0] <= 2.)
        & (np.linalg.norm(imu[:, 1:4], axis=1) < .03)
        & (np.abs(np.linalg.norm(imu[:, 4:7], axis=1) - 9.80665) < .3)
        & (dt > 0) & (dt <= 1.5 * median_dt)
    )
    raw = groups(quiet)
    windows = []
    # Brake release and settling can pass speed/magnitude gates. Use the middle
    # of stops of at least 5 s, excluding one second at each end. Results from
    # untrimmed gating are also reported to expose this selection's effect.
    for first, last in raw:
        start, end = imu[first, 0] - dt[first], imu[last - 1, 0]
        if end - start >= 5:
            a = first + np.searchsorted(imu[first:last, 0], start + 1.)
            b = first + np.searchsorted(imu[first:last, 0], end - 1., side="right")
            if b > a:
                windows.append((a, b))
    results = [allan(imu, dt, windows, target) for target in [.1, .5, 1., 5., 10.]]
    untrimmed = [allan(imu, dt, raw, target) for target in [.1, .5, 1.]]
    stop_means, ten_second_means = [], []
    for first, last in windows:
        duration = float(dt[first:last].sum())
        mean = (dt[first:last, None] * imu[first:last, 1:7]).sum(axis=0) / duration
        end = float(imu[last - 1, 0])
        stop_means.append(dict(start_s=end-duration, end_s=end, center_s=end-duration/2,
                               duration_s=duration, mean=mean.tolist()))
        durations, means, centers = clusters(imu, dt, first, last, 10.)
        for d, value, center in zip(durations, means, centers, strict=True):
            ten_second_means.append(dict(center_s=float(center), duration_s=float(d),
                                         mean=value.tolist()))
    means = np.array([x["mean"][:3] for x in stop_means])
    drift = dict(stop_means=stop_means, ten_second_means=ten_second_means)
    if len(means):
        drift["gyro_mean_range_radps"] = np.ptp(means, axis=0).tolist()
        drift["gyro_mean_p10_p50_p90_radps"] = np.quantile(means, [.1, .5, .9], axis=0).tolist()
    if len(means) > 1:
        q_white = np.array(results[1]["white_intensity"][:3]) if results[1] else np.zeros(3)
        centers = np.array([x["center_s"] for x in stop_means])
        durations = np.array([x["duration_s"] for x in stop_means])
        differences = np.diff(means, axis=0)
        # Random-walk mean differences have q*(center spacing -(T0+T1)/6).
        span = np.diff(centers) - (durations[:-1] + durations[1:]) / 6
        variance_white = q_white * (1 / durations[:-1, None] + 1 / durations[1:, None])
        q_bias_raw = np.maximum(0., differences**2 - variance_white) / span[:, None]
        # Different stopped headings can change measured Earth rate by <=2Ω.
        bounded = np.maximum(0., np.abs(differences) - 2 * EARTH_RATE)
        q_bias_bounded = np.maximum(0., bounded**2 - variance_white) / span[:, None]
        drift["adjacent_stop_pairs"] = len(differences)
        drift["gyro_bias_walk_raw_q_p10_p50_p90"] = np.quantile(q_bias_raw, [.1, .5, .9], axis=0).tolist()
        drift["gyro_bias_walk_earth_bounded_q_p10_p50_p90"] = np.quantile(q_bias_bounded, [.1, .5, .9], axis=0).tolist()
        drift["adjacent_mean_changes_radps"] = differences.tolist()
        drift["adjacent_effective_spans_s"] = span.tolist()
    return dict(dataset=directory.name, imu_rows=len(imu), sample_period_s=median_dt,
                total_duration_s=float(imu[-1, 0]-imu[0, 0]),
                gated_duration_s=float(dt[quiet].sum()), retained_stop_count=len(windows),
                retained_duration_s=float(sum(dt[a:b].sum() for a, b in windows)),
                allan=results, untrimmed_allan=untrimmed, drift=drift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPOSITORY / "web/datasets")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "target/noise-characterization")
    parser.add_argument("--dataset", action="append", choices=DATASETS,
                        help="Audit only the named recording; repeat for a subset.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [analyze(args.root / dataset) for dataset in (args.dataset or DATASETS)]
    report = dict(axes=AXES, units=dict(gyro="rad²/s", force="m²/s³", gyro_bias_walk="rad²/s³"),
                  gates=dict(gnss_speed_mps=.35, gyro_norm_radps=.03, gravity_norm_error_mps2=.3,
                             maximum_receiver_interval_s=2., minimum_stop_s=5., trim_each_end_s=1.),
                  datasets=results)
    (args.output / "raw-quiet-noise.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "white-intensity.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["dataset", "tau_s", "pairs", *AXES])
        for result in results:
            for value in result["allan"]:
                if value:
                    writer.writerow([result["dataset"], value["effective_duration_s"], value["pairs"], *value["white_intensity"]])
    for result in results:
        print(result["dataset"], "quiet_s", round(result["retained_duration_s"], 2), "stops", result["retained_stop_count"])
        for value in result["allan"]:
            if value:
                print("tau", round(value["effective_duration_s"], 4), "pairs", value["pairs"], "Q", np.array(value["white_intensity"]))
        print("gyro mean range", result["drift"].get("gyro_mean_range_radps"))
        print("bias walk q90 raw", result["drift"].get("gyro_bias_walk_raw_q_p10_p50_p90", [None]*3)[2])
        print("bias walk q90 Earth bounded", result["drift"].get("gyro_bias_walk_earth_bounded_q_p10_p50_p90", [None]*3)[2])


if __name__ == "__main__":
    main()
