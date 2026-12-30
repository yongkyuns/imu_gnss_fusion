#!/usr/bin/env python3
"""Summarize the native playback probe and matched 105–200 s CPU window."""
from argparse import ArgumentParser
from pathlib import Path
import bisect
import csv
import json
import re


def interpolate(samples, epoch):
    samples = sorted(samples, key=lambda row: row['t_s'])
    i = bisect.bisect_left([row['t_s'] for row in samples], epoch)
    assert 0 < i < len(samples), (i, len(samples), epoch)
    lo, hi = samples[i-1], samples[i]
    return lo['cpu_s'] + (hi['cpu_s']-lo['cpu_s']) * (epoch-lo['t_s']) / (hi['t_s']-lo['t_s'])


def write_csv(root, name, rows):
    if rows:
        with (root/name).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def summarize(root, mode):
    result = json.loads((root/'candidate-samples.json').read_text())
    raw = (root/'candidate-console.log').read_text(errors='replace').replace('\\r', '\r').replace('\\n', '\n')
    cpu = result['cpu']
    workers = []
    for pid in sorted({row['pid'] for row in cpu}):
        samples = [row for row in cpu if row['pid'] == pid]
        name = samples[0]['task']
        if name not in ('fusion-service', 'Idle_Task', 'motion_tracker'):
            continue
        lo, hi = (interpolate(samples, t) for t in (105, 200))
        workers.append(dict(mode=mode, pid=pid, task=name, window_start_s=105,
            window_end_s=200, cpu_s=hi-lo, one_core_duty_pct=100*(hi-lo)/95))
    fusion = next(row for row in workers if row['task'] == 'fusion-service')
    idle = [row for row in workers if row['task'] == 'Idle_Task']
    assert len(idle) == 2
    size = result['stack'][0]['size']
    used = max(row['used'] for row in result['stack'])
    assert all(row['size'] == size for row in result['stack'])

    timing = []
    for operation, count, total, maximum, over, lane, seq in re.findall(
        r'timing (imu|gnss|reset|publish|capture_age) count=(\d+) total_us=(\d+) '
        r'max_us=(\d+) over_15ms=(\d+) peak_lane=(\d+) peak_sequence=(\d+)', raw):
        timing.append(dict(mode=mode, operation=operation, count=int(count), total_us=int(total),
            mean_us=int(total)/max(1,int(count)), max_us=int(maximum), over_15ms=int(over),
            peak_lane=int(lane), peak_sequence=int(seq)))
    unique = {row['operation']: row for row in timing}
    assert set(unique) == {'imu','gnss','reset','publish','capture_age'}, list(unique)
    assert all(unique[row['operation']] == row for row in timing)
    late = {int(a): int(b) for a,b in re.findall(r'GNSS delivery lane=(\d+) beyond_released=(\d+)', raw)}
    assert set(late) == {1,2}
    gnss = []
    for lane, name, count, minimum, mean, maximum, buckets in re.findall(
        r'GNSS delivery lane=(\d+) (capture_age_at_submit|inbox_age|latest_imu_lag) '
        r'count=(\d+) min_us=(\d+) mean_us=(\d+) max_us=(\d+) '
        r'buckets_30_60_90_120_150_200_ms=\[([^\]]+)\]', raw):
        gnss.append(dict(mode=mode,lane=int(lane),measurement=name,count=int(count),
            min_us=int(minimum),mean_us=int(mean),max_us=int(maximum),buckets=buckets))
    stopped = re.findall(r'stopped inputs=(\d+) outputs=(\d+) continuity_resets=(\d+)', raw)
    assert stopped
    inputs, outputs, resets = map(int, stopped[-1])
    health = re.findall(r'IMU ([12]) (\w+), fresh=(true|false), usable=(true|false), '
        r'tilt=(true|false), yaw=(true|false), t_us=(?:None|Some\(\d+\)), seq=(\d+)/(\d+), '
        r'gaps=(\d+), rejected=(\d+)/(\d+), issue=(None|Some\([^)]*\))',raw)
    assert health
    final = {i: next(row for row in health[::-1] if int(row[0]) == i and row[-1] != 'Some(SourceFailed)') for i in (1,2)}
    metrics = dict(mode=mode, worker_cpu_pct=fusion['one_core_duty_pct'],
        worker_cpu_window_s=fusion['cpu_s'], worker_cpu_total_last_s=max(row['cpu_s'] for row in cpu if row['task']=='fusion-service'),
        total_two_core_busy_pct=100-sum(row['one_core_duty_pct'] for row in idle)/2,
        stack_size_bytes=size, stack_used_bytes=used, stack_headroom_pct=100*(size-used)/size,
        imu_count=unique['imu']['count'], imu_mean_us=unique['imu']['mean_us'],
        imu_max_us=unique['imu']['max_us'], imu_over_15ms=unique['imu']['over_15ms'],
        capture_age_mean_us=unique['capture_age']['mean_us'], capture_age_max_us=unique['capture_age']['max_us'],
        gnss_count=unique['gnss']['count'], inputs=inputs, outputs=outputs, continuity_resets=resets,
        late_gnss=sum(late.values()), final_active_lane1=final[1][1], final_active_lane2=final[2][1],
        lane1_gaps=int(final[1][8]), lane2_gaps=int(final[2][8]),
        lane1_imu_rejected=int(final[1][9]), lane2_imu_rejected=int(final[2][9]),
        lane1_gnss_rejected=int(final[1][10]), lane2_gnss_rejected=int(final[2][10]))
    write_csv(root, 'physical-summary.csv', [metrics])
    write_csv(root, 'worker-cpu-interval.csv', workers)
    write_csv(root, 'physical-timing.csv', list(unique.values()))
    write_csv(root, 'worker-cpu-samples.csv', [dict(mode=mode, **row) for row in cpu])
    write_csv(root, 'stack-samples.csv', result['stack'])
    write_csv(root, 'physical-gnss-delivery.csv', list({tuple(row.values()):row for row in gnss}.values()))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', required=True)
    args = parser.parse_args()
    summarize(args.root, args.mode)
