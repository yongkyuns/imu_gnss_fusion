#!/usr/bin/env python3
"""Measure a matched NXRS CoreS3 playback with verified full-flash restoration."""
from argparse import ArgumentParser
from decimal import Decimal
from pathlib import Path
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

import serial
from serial.tools.list_ports import comports

FLASH_BYTES = 16 * 1024 * 1024
CPU_RE = re.compile(r'(?:\d+\.\d{9},)+\d+\.\d{9}')
MAC_RE = re.compile(r'^MAC:[ \t]+((?:[0-9a-f]{2}:){5}[0-9a-f]{2})$', re.I | re.M)


class Console:
    def __init__(self, port, log):
        self.log = log
        self.port = serial.Serial(port=None, baudrate=115200, timeout=.10, write_timeout=2)
        self.port.port = port
        self.port.dtr = False
        self.port.rts = False
        self.port.open()

    def read(self, duration, prompt=False):
        deadline = time.monotonic() + duration
        data = bytearray()
        while time.monotonic() < deadline:
            chunk = self.port.read(self.port.in_waiting or 1)
            if chunk:
                self.log.write(chunk)
                self.log.flush()
                data.extend(chunk)
                if prompt and b'nsh>' in data:
                    return data.decode(errors='replace')
        if prompt:
            raise RuntimeError('NSH command prompt timeout')
        return data.decode(errors='replace')

    def command(self, command, timeout=8):
        for byte in (command + '\r').encode():
            self.port.write(bytes([byte]))
            time.sleep(.009)
        return self.read(timeout, prompt=True)

    def close(self):
        self.port.close()


def task_ids(response):
    result = {}
    for line in response.splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            if 'IDLE' in fields[1:] and any(x in fields[1:] for x in ('CPU0', 'CPU1')):
                result[int(fields[0])] = 'Idle_Task'
            for name in ('fusion-service', 'Idle_Task', 'motion_tracker', 'imu-acquire', 'gnss-acquire'):
                if name in fields[1:]:
                    result[int(fields[0])] = name
                    break
    return result


def cpu_sample(console, pid, name, epoch):
    for _ in range(5):
        start = time.monotonic()
        try:
            response = console.command(f'cat /proc/{pid}/critmon', timeout=5)
        except RuntimeError:
            continue
        end = time.monotonic()
        found = [line.strip() for line in response.splitlines() if CPU_RE.fullmatch(line.strip())]
        if len(found) == 1:
            return dict(pid=pid, task=name, t_s=(start+end)/2-epoch,
                        cpu_s=float(Decimal(found[0].split(',')[-1])))
    raise RuntimeError(f'No usable CPU counter for {name} pid {pid}')


def capture(root, port):
    time.sleep(3)
    samples, stacks = [], []
    with (root/'candidate-console.log').open('wb') as log:
        console = Console(port, log)
        try:
            console.port.write(b'\r')
            console.read(8, prompt=True)
            console.command('cat /proc/meminfo')
            epoch = time.monotonic()
            console.command('motion_tracker --frames 1050 --interval-ms 200 &', timeout=12)
            tasks = {}
            while time.monotonic() < epoch + 25:
                tasks = task_ids(console.command('ps', timeout=10))
                if 'fusion-service' in tasks.values():
                    break
                console.read(1)
            workers = [pid for pid, name in tasks.items() if name == 'fusion-service']
            assert len(workers) == 1, 'Expected one live fusion worker'
            pid = workers[0]
            print(f'Tracker started, worker PID {pid}', flush=True)
            next_sample = time.monotonic() - epoch
            while next_sample < 207 and time.monotonic() - epoch < 207:
                now = time.monotonic() - epoch
                while now < next_sample:
                    console.command('cat /dev/kmsg', timeout=8)
                    now = time.monotonic() - epoch
                    if now < next_sample:
                        console.read(min(1.4, next_sample-now))
                    now = time.monotonic() - epoch
                try:
                    sample = cpu_sample(console, pid, 'fusion-service', epoch)
                    samples.append(sample)
                except RuntimeError as error:
                    print(error, flush=True)
                    next_sample = time.monotonic() - epoch + 1
                    continue
                t = sample['t_s']
                try:
                    stack = console.command(f'cat /proc/{pid}/stack')
                except RuntimeError:
                    stack = ''
                size = re.search(r'StackSize:\s*(\d+)', stack)
                used = re.search(r'StackUsed:\s*(\d+)', stack)
                if size and used:
                    stacks.append(dict(t_s=t, size=int(size[1]), used=int(used[1])))
                if 95 <= t <= 205:
                    for worker_id, name in tasks.items():
                        if name in ('Idle_Task', 'motion_tracker'):
                            try:
                                samples.append(cpu_sample(console, worker_id, name, epoch))
                            except RuntimeError:
                                pass
                (root/'candidate-samples.json').write_text(json.dumps(
                    {'cpu': samples, 'stack': stacks, 'tasks': tasks}, indent=2))
                peak = f'stack={stacks[-1]["used"]}/{stacks[-1]["size"]}' if stacks else ''
                print(f't={t:.1f}s fusion_cpu={sample["cpu_s"]:.2f}s {peak}', flush=True)
                next_sample += 9
                if next_sample >= 207 and t < 200:
                    next_sample = 202
                if next_sample < time.monotonic() - epoch:
                    next_sample = time.monotonic() - epoch + 1
            while time.monotonic() < epoch + 222:
                console.command('cat /dev/kmsg', timeout=8)
                console.read(1)
            console.command('cat /proc/meminfo')
            console.command('ps')
        finally:
            console.close()
    print('Capture complete', flush=True)


def interrupted(sig, frame):
    raise KeyboardInterrupt(f'signal {sig}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--identity', required=True, type=Path,
                        help='Prior identified device flash_id receipt')
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--port', default='/dev/cu.usbmodem101')
    parser.add_argument('--lease', default='/private/tmp/nxrs-cores3-usbmodem101.lock', type=Path)
    args = parser.parse_args()
    root, port = args.root.resolve(), args.port
    backup = root/'private-original.bin'

    def identify():
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if any(p.device == port and p.vid == 0x303a and p.pid == 0x1001 for p in comports()):
                return
            time.sleep(.5)
        raise RuntimeError('Identified CoreS3 serial device unavailable')

    def flash(label, *arguments, after='hard_reset'):
        identify()
        command = [sys.executable, '-m', 'esptool', '--chip', 'esp32s3', '--port', port,
                   '--baud', '921600', '--before', 'default_reset', '--after', after,
                   *map(str, arguments)]
        print(f'{label}: {arguments[0]}', flush=True)
        file = root/f'{label}.log'
        with file.open('wb') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'esptool failed at {label}; see protected log')
        return file.read_text(errors='replace')

    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with args.lease.open('a+') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = MAC_RE.search(args.identity.read_text()).group(1).lower()
        detected = flash('original-id', 'flash_id', after='no_reset_stub')
        assert MAC_RE.search(detected).group(1).lower() == expected
        assert 'Detected flash size: 16MB' in detected and not backup.exists()
        flash('original-backup', 'read_flash', 0, FLASH_BYTES, backup, after='no_reset_stub')
        assert backup.stat().st_size == FLASH_BYTES
        flash('original-verify', 'verify_flash', 0, backup, after='no_reset_stub')
        digest = hashlib.file_digest(backup.open('rb'), 'sha256').hexdigest()
        print('Full original flash backup verified', flush=True)
        written = False
        try:
            image = root/'image/nuttx.bin'
            config = root/'image/resolved.config'
            abi_file = root/'image/abi-report.json'
            deadline = time.monotonic() + 600
            while not (image.is_file() and config.is_file() and abi_file.is_file()):
                if time.monotonic() > deadline:
                    raise RuntimeError('Matched firmware build did not finish')
                time.sleep(2)
            assert hashlib.sha256(config.read_bytes()).hexdigest() == args.config_sha256
            abi = json.loads(abi_file.read_text())
            assert not abi['errors'] and abi['probe_abi_compatible']
            written = True
            flash('candidate-write', 'write_flash', '--flash_size', 'keep', '-u', 0, image)
            flash('candidate-verify', 'verify_flash', 0, image)
            identify()
            capture(root, port)
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            if written:
                flash('restore-write', 'write_flash', '--flash_size', 'keep', 0, backup,
                      after='no_reset_stub')
            flash('restore-verify', 'verify_flash', 0, backup, after='hard_reset')
            (root/'restore.json').write_text(json.dumps({'restored': True, 'verified': True,
                'flash_bytes': FLASH_BYTES, 'backup_sha256': digest})+'\n')
            backup.unlink()
            print('Original full flash restored and verified; board restarted', flush=True)


if __name__ == '__main__':
    main()
