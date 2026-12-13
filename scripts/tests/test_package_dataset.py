#!/usr/bin/env python3

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "package_dataset.py"
sys.path.insert(0, str(ROOT / "scripts"))
import package_dataset

IMU_CSV = """t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2
0.0,0.1,0.2,0.3,1.0,2.0,3.0
0.01,0.4,0.5,0.6,4.0,5.0,6.0
"""

GNSS_CSV = """t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps,heading_rad
0.0,32.0,120.0,5.0,1.0,2.0,0.0,0.5,0.5,0.8,0.2,0.2,0.3,nan
0.5,32.1,120.1,5.5,1.5,2.5,0.1,0.5,0.5,0.8,0.2,0.2,0.3,1.2
"""

REFERENCE_ATTITUDE_CSV = """t_s,roll_deg,pitch_deg,yaw_deg
0.0,1.0,2.0,3.0
0.5,1.5,2.5,3.5
"""

REFERENCE_MOTION_CSV = """t_s,wx_radps,wy_radps,wz_radps,ax_mps2,ay_mps2,az_mps2
0.0,0.01,0.02,0.03,0.1,0.2,0.3
0.5,0.04,0.05,0.06,0.4,0.5,0.6
"""


class PackageDatasetTests(unittest.TestCase):
    def test_named_independent_heading_columns_preserve_legacy_layouts(self) -> None:
        base = package_dataset.GNSS_HEADER[:13]
        values = ["0", "43", "-79", "120", "0", "0", "0", "3", "3", "5", "0.5", "0.6", "0.7"]
        for fields, angles in [
            ([], []),
            (["heading_rad"], ["0"]),
            (["course_rad"], ["NaN"]),
            (["independent_heading_rad"], ["0"]),
            (["independent_heading_rad", "course_rad"], ["NaN", "1.2"]),
            (package_dataset.GNSS_COVARIANCE_COLUMNS + ["independent_heading_rad"], ["0.1", "0", "0", "NaN"]),
        ]:
            with self.subTest(fields=fields):
                csv = ",".join(base + fields) + "\n" + ",".join(values + angles) + "\n"
                self.assertEqual(package_dataset.validate_csv(csv, package_dataset.GNSS_HEADER, "gnss.csv").rows, 1)
        for fields in [["heading_rad", "course_rad"], ["independent_heading_rad"] * 2, ["vel_cov_ne_m2ps2"]]:
            self.assertFalse(package_dataset.valid_gnss_header(base + fields))

    def test_packages_partial_velocity_and_declares_actual_covariance_columns(self) -> None:
        header = package_dataset.GNSS_HEADER + package_dataset.GNSS_COVARIANCE_COLUMNS
        gnss = ",".join(header) + "\n" + (
            "0,43,-79,120,2,3,NaN,3,3,5,0.5,0.6,NaN,NaN,0.1,0,0\n"
            "1,43,-79,120,NaN,NaN,NaN,3,3,5,NaN,NaN,NaN,NaN,0,0,0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "generic"
            source.mkdir()
            (source / "imu.csv").write_text(IMU_CSV, encoding="utf-8")
            (source / "gnss.csv").write_text(gnss, encoding="utf-8")
            output = Path(tmp) / "hosted"
            subprocess.run(
                [sys.executable, str(SCRIPT), str(source), str(output)],
                cwd=ROOT, check=True, text=True, capture_output=True,
            )
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["files"]["gnss"]["columns"], header)
            self.assertEqual(read_gzip_text(output / "gnss.csv.gz"), gnss)

    def test_partial_velocity_does_not_allow_nonfinite_position_or_covariance(self) -> None:
        header = package_dataset.GNSS_HEADER + package_dataset.GNSS_COVARIANCE_COLUMNS
        for index, value in [(0, "NaN"), (1, "NaN"), (7, "NaN"), (14, "NaN"), (4, "inf")]:
            row = ["0", "43", "-79", "120", "2", "3", "NaN", "3", "3", "5", "0.5", "0.6", "NaN", "NaN", "0.1", "0", "0"]
            row[index] = value
            data = ",".join(header) + "\n" + ",".join(row) + "\n"
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "not finite"):
                    package_dataset.validate_csv(data, package_dataset.GNSS_HEADER, "gnss.csv")

    def test_packages_generic_replay_as_hosted_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "generic"
            source.mkdir()
            (source / "imu.csv").write_text(IMU_CSV, encoding="utf-8")
            (source / "gnss.csv").write_text(GNSS_CSV, encoding="utf-8")
            (source / "reference_attitude.csv").write_text(
                REFERENCE_ATTITUDE_CSV, encoding="utf-8"
            )
            (source / "reference_motion.csv").write_text(
                REFERENCE_MOTION_CSV, encoding="utf-8"
            )
            output = tmp_path / "hosted"

            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(source),
                    str(output),
                    "--dataset-id",
                    "fixture",
                ],
                cwd=ROOT,
                check=True,
                text=True,
                capture_output=True,
            )

            self.assertIn("imu_samples=2 gnss_samples=2", result.stdout)
            self.assertEqual(read_gzip_text(output / "imu.csv.gz"), IMU_CSV)
            self.assertEqual(read_gzip_text(output / "gnss.csv.gz"), GNSS_CSV)
            self.assertEqual(
                read_gzip_text(output / "reference_attitude.csv.gz"),
                REFERENCE_ATTITUDE_CSV,
            )
            self.assertEqual(
                read_gzip_text(output / "reference_motion.csv.gz"),
                REFERENCE_MOTION_CSV,
            )

            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["dataset_id"], "fixture")
            self.assertEqual(manifest["schema"], "generic-replay-v1")
            self.assertEqual(manifest["source"]["format"], "generic")
            self.assertEqual(
                manifest["samples"], {"imu": 2, "gnss": 2, "reference_attitude": 2}
                | {"reference_motion": 2}
            )
            self.assertEqual(manifest["files"]["imu"]["path"], "imu.csv.gz")
            self.assertEqual(manifest["files"]["gnss"]["path"], "gnss.csv.gz")
            self.assertEqual(
                manifest["files"]["reference_attitude"]["path"],
                "reference_attitude.csv.gz",
            )
            self.assertEqual(
                manifest["files"]["reference_motion"]["path"],
                "reference_motion.csv.gz",
            )
            self.assertEqual(manifest["time_span_s"], {"start": 0.0, "end": 0.5})

    def test_rejects_raw_binary_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_log = tmp_path / "drive.bin"
            raw_log.write_bytes(b"\xb5\x62")
            output = tmp_path / "hosted"

            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(raw_log), str(output)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("raw binary logs are not supported", result.stderr)


def read_gzip_text(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return handle.read()


if __name__ == "__main__":
    unittest.main()
