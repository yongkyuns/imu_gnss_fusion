#!/usr/bin/env python3
"""Tests for export_motionfusion.py."""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_motionfusion


class ExportMotionFusionTests(unittest.TestCase):
    def test_exports_web_csvs_and_summary(self) -> None:
        log = {
            "schemaVersion": 1,
            "id": "00000000-0000-0000-0000-000000000001",
            "name": "unit-test",
            "startTime": "2026-05-13T12:00:00.000Z",
            "appVersion": "0",
            "buildNumber": "0",
            "events": [
                {
                    "schemaVersion": 1,
                    "kind": "imu",
                    "elapsedSec": 0.0,
                    "wallTime": "2026-05-13T12:00:00.000Z",
                    "imu": {
                        "sourceUptimeSec": 100.0,
                        "accelXMps2": 0.0,
                        "accelYMps2": 0.0,
                        "accelZMps2": 9.81,
                        "gyroXRadps": 0.1,
                        "gyroYRadps": 0.0,
                        "gyroZRadps": 0.0,
                        "attitudeReferenceFrame": export_motionfusion.SENSOR_FUSION_SPECIFIC_FORCE_FRAME,
                    },
                    "gnss": None,
                    "barometer": None,
                },
                {
                    "schemaVersion": 1,
                    "kind": "gnss",
                    "elapsedSec": 0.5,
                    "wallTime": "2026-05-13T12:00:00.500Z",
                    "imu": None,
                    "gnss": {
                        "latitudeDeg": 43.0,
                        "longitudeDeg": -79.0,
                        "altitudeM": 120.0,
                        "horizontalAccuracyM": 3.0,
                        "verticalAccuracyM": 5.0,
                        "speedMps": 2.0,
                        "courseDeg": 90.0,
                        "speedAccuracyMps": 0.5,
                        "courseAccuracyDeg": 2.0,
                        "positionNorthM": None,
                        "positionEastM": None,
                        "positionDownM": None,
                        "velocityNorthMps": None,
                        "velocityEastMps": None,
                        "velocityDownMps": None,
                    },
                    "barometer": None,
                },
                {
                    "schemaVersion": 1,
                    "kind": "imu",
                    "elapsedSec": 1.0,
                    "wallTime": "2026-05-13T12:00:01.000Z",
                    "imu": {
                        "sourceUptimeSec": 101.0,
                        "accelXMps2": 1.0,
                        "accelYMps2": 2.0,
                        "accelZMps2": 3.0,
                        "gyroXRadps": 0.0,
                        "gyroYRadps": 0.2,
                        "gyroZRadps": 0.0,
                        "attitudeReferenceFrame": export_motionfusion.SENSOR_FUSION_SPECIFIC_FORCE_FRAME,
                    },
                    "gnss": None,
                    "barometer": None,
                },
                {
                    "schemaVersion": 1,
                    "kind": "gnss",
                    "elapsedSec": 1.5,
                    "wallTime": "2026-05-13T12:00:01.500Z",
                    "imu": None,
                    "gnss": {
                        "latitudeDeg": 43.0,
                        "longitudeDeg": -79.0,
                        "altitudeM": 120.0,
                        "horizontalAccuracyM": 3.0,
                        "verticalAccuracyM": 5.0,
                        "speedMps": None,
                        "courseDeg": None,
                        "speedAccuracyMps": None,
                        "courseAccuracyDeg": None,
                        "positionNorthM": None,
                        "positionEastM": None,
                        "positionDownM": None,
                        "velocityNorthMps": None,
                        "velocityEastMps": None,
                        "velocityDownMps": None,
                    },
                    "barometer": None,
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "sample.motionfusion"
            output_dir = Path(tmp) / "export"
            input_path.write_text(json.dumps(log), encoding="utf-8")

            result = export_motionfusion.export_motionfusion(input_path, output_dir)

            self.assertEqual(result.imu_csv, (output_dir / "imu.csv").resolve())
            self.assertEqual(result.gnss_csv, (output_dir / "gnss.csv").resolve())
            self.assertEqual(result.summary_txt, (output_dir / "summary.txt").resolve())
            self.assertEqual(result.duration_s, 1.5)
            self.assertEqual(result.skipped_gnss_invalid_position, 0)

            with result.imu_csv.open(newline="", encoding="utf-8") as file:
                imu_rows = list(csv.reader(file))
            self.assertEqual(imu_rows[0], export_motionfusion.IMU_HEADER)
            self.assertEqual(len(imu_rows), 3)
            self.assertAlmostEqual(float(imu_rows[1][4]), 0.0, places=12)
            self.assertAlmostEqual(float(imu_rows[1][5]), 0.0, places=12)
            self.assertAlmostEqual(float(imu_rows[1][6]), 9.81, places=12)
            self.assertAlmostEqual(float(imu_rows[2][4]), 1.0, places=12)
            self.assertAlmostEqual(float(imu_rows[2][5]), 2.0, places=12)
            self.assertAlmostEqual(float(imu_rows[2][6]), 3.0, places=12)

            with result.gnss_csv.open(newline="", encoding="utf-8") as file:
                gnss_rows = list(csv.reader(file))
            self.assertEqual(gnss_rows[0], export_motionfusion.GNSS_HEADER)
            self.assertEqual(len(gnss_rows), 3)
            self.assertAlmostEqual(float(gnss_rows[1][4]), 0.0, places=12)
            self.assertAlmostEqual(float(gnss_rows[1][5]), 2.0, places=12)
            self.assertAlmostEqual(float(gnss_rows[1][10]), 2.0 * math.radians(2.0), places=12)
            self.assertAlmostEqual(float(gnss_rows[1][11]), 0.5, places=12)
            for index in [6, 12, 13]:
                self.assertTrue(math.isnan(float(gnss_rows[1][index])))
            for index in [4, 5, 6, 10, 11, 12, 13]:
                self.assertTrue(math.isnan(float(gnss_rows[2][index])))

            summary = result.summary_txt.read_text(encoding="utf-8")
            self.assertIn("counts: imu=2 gnss=2 barometer=0", summary)
            self.assertIn("imu_active: start_s=0.000 end_s=1.000 duration_s=1.000 rate_hz=1.000", summary)
            self.assertIn("gnss_active: start_s=0.500 end_s=1.500 duration_s=1.000 rate_hz=1.000", summary)
            self.assertIn("gnss_velocity_rows: explicit=0 derived_velocity=1 position_only=1", summary)
            self.assertIn("skipped_invalid_gnss_position_rows: 0", summary)
            self.assertIn("stream_health: OK", summary)
            self.assertIn("accel_magnitude_mps2:", summary)
            self.assertIn("gyro_magnitude_radps:", summary)

    def test_summary_flags_stream_health_regressions(self) -> None:
        events = []
        for t_s in [0.0, 0.01, 0.02, 0.03, 2.5]:
            events.append(imu_event(t_s))
        for t_s in [0.5, 1.5, 2.5, 3.5, 9.0]:
            events.append(gnss_event(t_s, speed_mps=4.0, course_deg=0.0))
        events.append(gnss_event(9.5, speed_mps=None, course_deg=None))
        events.append(
            {
                "schemaVersion": 1,
                "kind": "barometer",
                "elapsedSec": 10.0,
                "wallTime": "2026-05-13T12:00:10.000Z",
                "imu": None,
                "gnss": None,
                "barometer": {"relativeAltitudeM": 0.0, "pressureKpa": 100.0},
            }
        )
        log = {
            "schemaVersion": 1,
            "id": "00000000-0000-0000-0000-000000000002",
            "name": "stream-health-test",
            "startTime": "2026-05-13T12:00:00.000Z",
            "appVersion": "0",
            "buildNumber": "0",
            "events": events,
        }

        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "sample.motionfusion"
            output_dir = Path(tmp) / "export"
            input_path.write_text(json.dumps(log), encoding="utf-8")

            result = export_motionfusion.export_motionfusion(input_path, output_dir)

            self.assertEqual(result.session_start_s, 0.0)
            self.assertEqual(result.session_end_s, 10.0)
            self.assertEqual(result.duration_s, 10.0)
            self.assertEqual(result.skipped_gnss_invalid_position, 0)

            summary = result.summary_txt.read_text(encoding="utf-8")
            self.assertIn("session_window_s: start=0.000 end=10.000", summary)
            self.assertIn("imu_active: start_s=0.000 end_s=2.500 duration_s=2.500 rate_hz=1.600", summary)
            self.assertIn("gnss_active: start_s=0.500 end_s=9.500 duration_s=9.000 rate_hz=0.556", summary)
            self.assertIn("stream_end_lag_s: imu_to_gnss_end=7.000 WARN, imu_to_session_end=7.500 WARN", summary)
            self.assertIn("imu_large_gaps: count=1 WARN max_s=2.470 threshold_s=1.000", summary)
            self.assertIn("gnss_large_gaps: count=1 WARN max_s=5.500 threshold_s=5.000", summary)
            self.assertIn("gnss_velocity_rows: explicit=0 derived_velocity=5 position_only=1", summary)
            self.assertIn("stream_health: WARN", summary)
            self.assertIn("imu_ended_before_gnss_end_by_7.000s", summary)
            self.assertIn("imu_ended_before_session_end_by_7.500s", summary)
            self.assertIn("imu_large_gaps_1", summary)
            self.assertIn("gnss_large_gaps_1", summary)
            self.assertNotIn("skipped_gnss_rows_", summary)

    def test_stationary_gnss_does_not_require_course(self) -> None:
        log = {
            "schemaVersion": 1,
            "id": "00000000-0000-0000-0000-000000000003",
            "name": "stationary-gnss-test",
            "startTime": "2026-05-13T12:00:00.000Z",
            "appVersion": "0",
            "buildNumber": "0",
            "events": [
                imu_event(0.0),
                gnss_event(0.5, speed_mps=0.0, course_deg=None),
                gnss_event(1.5, speed_mps=0.1, course_deg=None),
                gnss_event(2.5, speed_mps=0.5, course_deg=None),
                imu_event(3.0),
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "sample.motionfusion"
            output_dir = Path(tmp) / "export"
            input_path.write_text(json.dumps(log), encoding="utf-8")

            result = export_motionfusion.export_motionfusion(input_path, output_dir)

            self.assertEqual(result.skipped_gnss_invalid_position, 0)
            with result.gnss_csv.open(newline="", encoding="utf-8") as file:
                gnss_rows = list(csv.reader(file))
            self.assertEqual(len(gnss_rows), 4)
            self.assertAlmostEqual(float(gnss_rows[1][4]), 0.0, places=12)
            self.assertAlmostEqual(float(gnss_rows[1][5]), 0.0, places=12)
            self.assertAlmostEqual(float(gnss_rows[2][4]), 0.1, places=12)
            self.assertAlmostEqual(float(gnss_rows[2][5]), 0.0, places=12)
            self.assertTrue(math.isnan(float(gnss_rows[3][4])))
            for row in gnss_rows[1:]:
                self.assertTrue(math.isnan(float(row[10])))
                self.assertTrue(math.isnan(float(row[11])))
                self.assertTrue(math.isnan(float(row[12])))

            summary = result.summary_txt.read_text(encoding="utf-8")
            self.assertIn("gnss_velocity_rows: explicit=0 derived_velocity=2 position_only=3", summary)

    def test_specific_force_recordings_are_not_sign_flipped(self) -> None:
        row = export_motionfusion.parse_imu_row(
            0.0,
            {
                "accelXMps2": -1.0,
                "accelYMps2": 2.0,
                "accelZMps2": -9.81,
                "gyroXRadps": 0.1,
                "gyroYRadps": 0.2,
                "gyroZRadps": 0.3,
                "attitudeReferenceFrame": export_motionfusion.SENSOR_FUSION_SPECIFIC_FORCE_FRAME,
            },
            "unit",
        )

        self.assertEqual(row.accel, (-1.0, 2.0, -9.81))

    def test_velocity_covariance_includes_speed_and_course_uncertainty(self) -> None:
        row = export_motionfusion.parse_gnss_row(
            0.0,
            {
                "latitudeDeg": 43.0,
                "longitudeDeg": -79.0,
                "altitudeM": 120.0,
                "horizontalAccuracyM": 3.0,
                "verticalAccuracyM": 5.0,
                "speedMps": 20.0,
                "courseDeg": 90.0,
                "speedAccuracyMps": 0.5,
                "courseAccuracyDeg": 30.0,
                "positionNorthM": None,
                "positionEastM": None,
                "positionDownM": None,
                "velocityNorthMps": None,
                "velocityEastMps": None,
                "velocityDownMps": None,
            },
            "unit",
        )

        self.assertIsNotNone(row)
        assert row is not None
        self.assertAlmostEqual(row.vel_std_mps[0], 20.0 * math.radians(30.0), places=12)
        self.assertAlmostEqual(row.vel_std_mps[1], 0.5, places=12)
        self.assertTrue(math.isnan(row.velocity_ned_mps[2]))
        self.assertTrue(math.isnan(row.vel_std_mps[2]))
        self.assertTrue(math.isnan(row.heading_rad))

    def test_correlated_horizontal_covariance_survives_export(self) -> None:
        payload = gnss_event(0.0, speed_mps=10.0, course_deg=45.0)["gnss"]
        row = export_motionfusion.parse_gnss_row(0.0, payload, "unit")
        assert row is not None
        longitudinal = 0.5**2
        transverse = (10.0 * math.radians(2.0)) ** 2
        self.assertAlmostEqual(row.vel_std_mps[0] ** 2, (longitudinal + transverse) / 2)
        self.assertAlmostEqual(row.vel_std_mps[1] ** 2, (longitudinal + transverse) / 2)
        self.assertAlmostEqual(row.velocity_covariance_offdiag[0], (longitudinal - transverse) / 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gnss.csv"
            export_motionfusion.write_gnss_csv(path, [row])
            with path.open(newline="", encoding="utf-8") as file:
                values = list(csv.reader(file))
            self.assertEqual(len(values[0]), 17)
            self.assertAlmostEqual(float(values[1][14]), row.velocity_covariance_offdiag[0])

    def test_missing_uncertainty_keeps_position_and_known_speed_without_velocity_likelihood(self) -> None:
        payload = gnss_event(0.0, speed_mps=4.0, course_deg=45.0)["gnss"]
        payload["speedAccuracyMps"] = None
        payload["velocityNorthMps"] = 2.0
        payload["velocityEastMps"] = 3.0
        payload["velocityDownMps"] = 500.0
        row = export_motionfusion.parse_gnss_row(0.0, payload, "unit")
        assert row is not None
        self.assertEqual(row.velocity_ned_mps[:2], (2.0, 3.0))
        self.assertTrue(math.isnan(row.velocity_ned_mps[2]))
        self.assertTrue(all(math.isnan(x) for x in row.vel_std_mps))
        self.assertTrue(math.isnan(row.heading_rad))

    def test_missing_position_accuracy_is_rejected_without_a_fabricated_default(self) -> None:
        payload = gnss_event(0.0, speed_mps=4.0, course_deg=45.0)["gnss"]
        payload["horizontalAccuracyM"] = None
        self.assertIsNone(export_motionfusion.parse_gnss_row(0.0, payload, "unit"))

    def test_unsupported_imu_frame_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "attitudeReferenceFrame"):
            export_motionfusion.parse_imu_row(
                0.0,
                {
                    "accelXMps2": 1.0,
                    "accelYMps2": 2.0,
                    "accelZMps2": 3.0,
                    "gyroXRadps": 0.1,
                    "gyroYRadps": 0.2,
                    "gyroZRadps": 0.3,
                    "attitudeReferenceFrame": "rawAccelerometerGyro",
                },
                "unit",
            )


def imu_event(t_s: float) -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "kind": "imu",
        "elapsedSec": t_s,
        "wallTime": "2026-05-13T12:00:00.000Z",
        "imu": {
            "sourceUptimeSec": 100.0 + t_s,
            "accelXMps2": 0.0,
            "accelYMps2": 0.0,
            "accelZMps2": 9.81,
            "gyroXRadps": 0.0,
            "gyroYRadps": 0.0,
            "gyroZRadps": 0.0,
            "attitudeReferenceFrame": export_motionfusion.SENSOR_FUSION_SPECIFIC_FORCE_FRAME,
        },
        "gnss": None,
        "barometer": None,
    }


def gnss_event(t_s: float, *, speed_mps: float | None, course_deg: float | None) -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "kind": "gnss",
        "elapsedSec": t_s,
        "wallTime": "2026-05-13T12:00:00.000Z",
        "imu": None,
        "gnss": {
            "latitudeDeg": 43.0,
            "longitudeDeg": -79.0,
            "altitudeM": 120.0,
            "horizontalAccuracyM": 3.0,
            "verticalAccuracyM": 5.0,
            "speedMps": speed_mps,
            "courseDeg": course_deg,
            "speedAccuracyMps": 0.5 if speed_mps is not None else None,
            "courseAccuracyDeg": 2.0 if course_deg is not None else None,
            "positionNorthM": None,
            "positionEastM": None,
            "positionDownM": None,
            "velocityNorthMps": None,
            "velocityEastMps": None,
            "velocityDownMps": None,
        },
        "barometer": None,
    }


if __name__ == "__main__":
    unittest.main()
