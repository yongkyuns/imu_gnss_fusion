use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use sensor_fusion::{GnssSample, ImuSample};
use stack_algebra::robotics::Vector3;
use stack_algebra::{Matrix, Vector};

#[derive(Clone, Copy, Debug)]
pub struct GenericImuSample {
    pub t_s: f64,
    pub gyro_radps: [f64; 3],
    pub accel_mps2: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct GenericGnssSample {
    pub t_s: f64,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub height_m: f64,
    pub vel_ned_mps: [f64; 3],
    pub pos_std_m: [f64; 3],
    pub vel_std_mps: [f64; 3],
    /// Course or held course from the legacy `heading_rad` CSV column.
    /// Display data only: this does not establish car heading at rest.
    pub course_rad: Option<f64>,
    /// Independently measured car heading, for example from dual antennas.
    /// Only the explicitly named CSV column can supply this prior.
    pub independent_heading_rad: Option<f64>,
    /// Optional full-covariance terms in NE,ND,ED order, in m²/s².
    /// Legacy diagonal-covariance CSVs supply three zeros.
    pub velocity_covariance_offdiag: [f64; 3],
}

impl GenericGnssSample {
    /// Decode the legacy positional layout. Its optional angle is course,
    /// never an independent heading. Named extensions use the CSV parser.
    pub fn from_numeric_row(row: &[f64]) -> Result<Self> {
        if ![13, 14, 17].contains(&row.len()) {
            bail!(
                "GNSS rows require 13, 14, or 17 columns (the final 3 are velocity covariance off-diagonals)"
            );
        }
        Ok(Self {
            t_s: row[0],
            lat_deg: row[1],
            lon_deg: row[2],
            height_m: row[3],
            vel_ned_mps: [row[4], row[5], row[6]],
            pos_std_m: [row[7], row[8], row[9]],
            vel_std_mps: [row[10], row[11], row[12]],
            course_rad: row.get(13).copied().filter(|value| value.is_finite()),
            independent_heading_rad: None,
            velocity_covariance_offdiag: if row.len() == 17 {
                [row[14], row[15], row[16]]
            } else {
                [0.0; 3]
            },
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GenericReferencePositionSample {
    pub t_s: f64,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub height_m: f64,
    pub vel_ned_mps: [f64; 3],
    pub heading_rad: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct GenericReferenceRpySample {
    pub t_s: f64,
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub yaw_deg: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct GenericReferenceMotionSample {
    pub t_s: f64,
    pub gyro_car_radps: [f64; 3],
    pub accel_car_mps2: [f64; 3],
}

pub fn load_imu_samples(dir: &Path) -> Result<Vec<GenericImuSample>> {
    let rows = read_rows(&dir.join("imu.csv"), 7)?;
    Ok(rows
        .into_iter()
        .map(|row| GenericImuSample {
            t_s: row[0],
            gyro_radps: [row[1], row[2], row[3]],
            accel_mps2: [row[4], row[5], row[6]],
        })
        .collect())
}

pub fn load_gnss_samples(dir: &Path) -> Result<Vec<GenericGnssSample>> {
    let path = dir.join("gnss.csv");
    let text =
        fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    parse_gnss_csv_text(&text, &path.display().to_string())
}

/// Common native/browser reader. Optional angles are identified by their
/// column names so a legacy course cannot silently become a heading prior.
pub(crate) fn parse_gnss_csv_text(text: &str, label: &str) -> Result<Vec<GenericGnssSample>> {
    const REQUIRED: [&str; 13] = [
        "t_s",
        "lat_deg",
        "lon_deg",
        "height_m",
        "vn_mps",
        "ve_mps",
        "vd_mps",
        "pos_std_n_m",
        "pos_std_e_m",
        "pos_std_d_m",
        "vel_std_n_mps",
        "vel_std_e_mps",
        "vel_std_d_mps",
    ];
    let mut lines = text.lines();
    let header = lines.next().with_context(|| format!("{label} is empty"))?;
    let columns: Vec<_> = header.split(',').map(str::trim).collect();
    if !columns.starts_with(&REQUIRED) {
        bail!("{label} must begin with the 13 GNSS position/velocity columns");
    }
    let mut course = None;
    let mut heading = None;
    let mut covariance = [None; 3];
    for (index, name) in columns.iter().enumerate().skip(REQUIRED.len()) {
        let slot = match *name {
            "heading_rad" | "course_rad" => &mut course,
            "independent_heading_rad" => &mut heading,
            "vel_cov_ne_m2ps2" => &mut covariance[0],
            "vel_cov_nd_m2ps2" => &mut covariance[1],
            "vel_cov_ed_m2ps2" => &mut covariance[2],
            _ => bail!("{label} has unknown GNSS column {name}"),
        };
        if slot.replace(index).is_some() {
            bail!("{label} repeats GNSS column {name}");
        }
    }
    let covariance_columns = covariance.iter().flatten().count();
    if covariance_columns != 0 && covariance_columns != 3 {
        bail!("{label} must supply all three velocity covariance cross terms");
    }
    let mut samples = Vec::new();
    for (line_index, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row = line
            .split(',')
            .map(|value| {
                value.trim().parse::<f64>().with_context(|| {
                    format!("{label}:{} contains a non-numeric field", line_index + 2)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if row.len() != columns.len() {
            bail!(
                "{label}:{} expected {} columns",
                line_index + 2,
                columns.len()
            );
        }
        let mut sample = GenericGnssSample::from_numeric_row(&row[..REQUIRED.len()])?;
        let angle = |column: Option<usize>| {
            column
                .map(|index| row[index])
                .filter(|value| value.is_finite())
        };
        sample.course_rad = angle(course);
        sample.independent_heading_rad = angle(heading);
        sample.velocity_covariance_offdiag =
            covariance.map(|column| column.map_or(0.0, |index| row[index]));
        samples.push(sample);
    }
    Ok(samples)
}

pub fn load_reference_attitude_samples(dir: &Path) -> Result<Vec<GenericReferenceRpySample>> {
    load_optional_reference_rpy_samples(dir, "reference_attitude.csv")
}

pub fn load_reference_mount_samples(dir: &Path) -> Result<Vec<GenericReferenceRpySample>> {
    load_optional_reference_rpy_samples(dir, "reference_mount.csv")
}

pub fn load_reference_position_samples(dir: &Path) -> Result<Vec<GenericReferencePositionSample>> {
    let path = dir.join("reference_position.csv");
    if !path.exists() {
        return Ok(Vec::new());
    }
    parse_reference_position_rows(read_rows(&path, 8)?)
}

pub fn load_reference_motion_samples(dir: &Path) -> Result<Vec<GenericReferenceMotionSample>> {
    let path = dir.join("reference_motion.csv");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text =
        fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    parse_reference_motion_csv_text(&text, &path.display().to_string())
}

pub fn write_samples(
    dir: &Path,
    imu_samples: &[GenericImuSample],
    gnss_samples: &[GenericGnssSample],
) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    write_imu_csv(&dir.join("imu.csv"), imu_samples)?;
    write_gnss_csv(&dir.join("gnss.csv"), gnss_samples)?;
    Ok(())
}

pub fn fusion_imu_sample(sample: GenericImuSample) -> ImuSample {
    ImuSample {
        t_s: sample.t_s,
        gyro_radps: Vector3::new(
            sample.gyro_radps[0] as f32,
            sample.gyro_radps[1] as f32,
            sample.gyro_radps[2] as f32,
        ),
        accel_mps2: Vector3::new(
            sample.accel_mps2[0] as f32,
            sample.accel_mps2[1] as f32,
            sample.accel_mps2[2] as f32,
        ),
    }
}

pub fn fusion_gnss_sample(sample: GenericGnssSample) -> GnssSample {
    use sensor_fusion::VelocityMode;
    let available = |dimension: usize| {
        sample.vel_ned_mps[..dimension]
            .iter()
            .all(|x| x.is_finite())
            && sample.vel_std_mps[..dimension]
                .iter()
                .all(|x| x.is_finite() && *x > 0.0)
    };
    let velocity_mode = if available(3)
        && sample
            .velocity_covariance_offdiag
            .iter()
            .all(|x| x.is_finite())
    {
        VelocityMode::ThreeDimensional
    } else if available(2) && sample.velocity_covariance_offdiag[0].is_finite() {
        VelocityMode::Horizontal
    } else {
        VelocityMode::Unavailable
    };
    let velocity_covariance_ned = if velocity_mode != VelocityMode::Unavailable
        && sample.velocity_covariance_offdiag != [0.0; 3]
    {
        let [ne, nd, ed] = sample.velocity_covariance_offdiag.map(|x| x as f32);
        let std = sample.vel_std_mps.map(|x| x as f32);
        let mut covariance = [
            [std[0] * std[0], ne, 0.0],
            [ne, std[1] * std[1], 0.0],
            [0.0; 3],
        ];
        if velocity_mode == VelocityMode::ThreeDimensional {
            covariance[0][2] = nd;
            covariance[2][0] = nd;
            covariance[1][2] = ed;
            covariance[2][1] = ed;
            covariance[2][2] = std[2] * std[2];
        }
        Some(Matrix::from_rows(covariance))
    } else {
        None
    };
    GnssSample {
        t_s: sample.t_s,
        lat_deg: sample.lat_deg,
        lon_deg: sample.lon_deg,
        height_m: sample.height_m,
        // Unknown speed remains NaN when no velocity rows are available; it
        // must not become false evidence for stationary initialization.
        vel_ned_mps: Vector3::from_array(sample.vel_ned_mps.map(|x| x as f32)),
        pos_std_m: Vector::from_array(sample.pos_std_m.map(|x| x as f32)),
        vel_std_mps: Vector::from_array(sample.vel_std_mps.map(|x| x as f32)),
        heading_rad: sample.independent_heading_rad.map(|x| x as f32),
        velocity_mode,
        velocity_covariance_ned,
    }
}

fn load_optional_reference_rpy_samples(
    dir: &Path,
    name: &str,
) -> Result<Vec<GenericReferenceRpySample>> {
    let path = dir.join(name);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let rows = read_rows(&path, 4)?;
    Ok(rows
        .into_iter()
        .map(|row| GenericReferenceRpySample {
            t_s: row[0],
            roll_deg: row[1],
            pitch_deg: row[2],
            yaw_deg: row[3],
        })
        .collect())
}

fn parse_reference_position_rows(
    rows: Vec<Vec<f64>>,
) -> Result<Vec<GenericReferencePositionSample>> {
    Ok(rows
        .into_iter()
        .map(|row| GenericReferencePositionSample {
            t_s: row[0],
            lat_deg: row[1],
            lon_deg: row[2],
            height_m: row[3],
            vel_ned_mps: [row[4], row[5], row[6]],
            heading_rad: row.get(7).copied().filter(|v| v.is_finite()),
        })
        .collect())
}

pub(crate) fn parse_reference_motion_csv_text(
    text: &str,
    label: &str,
) -> Result<Vec<GenericReferenceMotionSample>> {
    let mut out = Vec::new();
    for (line_idx, line) in text.lines().enumerate() {
        if line_idx == 0 || line.trim().is_empty() {
            continue;
        }
        let row = line
            .split(',')
            .map(|part| {
                let trimmed = part.trim();
                if trimmed.eq_ignore_ascii_case("nan") {
                    Ok(f64::NAN)
                } else {
                    trimmed.parse::<f64>().with_context(|| {
                        format!("failed to parse numeric field in {label}: {line}")
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if !(row.len() == 7 || row.len() == 13) {
            bail!("{label} expected 7 or 13 columns per row");
        }
        out.push(reference_motion_sample_from_row(&row));
    }
    Ok(out)
}

fn reference_motion_sample_from_row(row: &[f64]) -> GenericReferenceMotionSample {
    let mut gyro = [row[1], row[2], row[3]];
    let mut accel = [row[4], row[5], row[6]];

    if row.len() >= 13 {
        for axis in 0..3 {
            if row[7 + axis] <= 0.0 {
                gyro[axis] = f64::NAN;
            }
            if row[10 + axis] <= 0.0 {
                accel[axis] = f64::NAN;
            }
        }
    } else if gyro
        .into_iter()
        .chain(accel)
        .all(|value| value.is_finite() && value.abs() <= 1.0e-12)
    {
        gyro = [f64::NAN; 3];
        accel = [f64::NAN; 3];
    }

    GenericReferenceMotionSample {
        t_s: row[0],
        gyro_car_radps: gyro,
        accel_car_mps2: accel,
    }
}

fn write_imu_csv(path: &Path, samples: &[GenericImuSample]) -> Result<()> {
    let file =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(w, "t_s,gx_radps,gy_radps,gz_radps,ax_mps2,ay_mps2,az_mps2")?;
    for s in samples {
        writeln!(
            w,
            "{},{},{},{},{},{},{}",
            s.t_s,
            s.gyro_radps[0],
            s.gyro_radps[1],
            s.gyro_radps[2],
            s.accel_mps2[0],
            s.accel_mps2[1],
            s.accel_mps2[2]
        )?;
    }
    Ok(())
}

fn write_gnss_csv(path: &Path, samples: &[GenericGnssSample]) -> Result<()> {
    let file =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    let full_covariance = samples
        .iter()
        .any(|s| s.velocity_covariance_offdiag != [0.0; 3]);
    let independent_heading = samples.iter().any(|s| s.independent_heading_rad.is_some());
    write!(
        w,
        "t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps,heading_rad"
    )?;
    if full_covariance {
        write!(w, ",vel_cov_ne_m2ps2,vel_cov_nd_m2ps2,vel_cov_ed_m2ps2")?;
    }
    if independent_heading {
        write!(w, ",independent_heading_rad")?;
    }
    writeln!(w)?;
    for s in samples {
        write!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.t_s,
            s.lat_deg,
            s.lon_deg,
            s.height_m,
            s.vel_ned_mps[0],
            s.vel_ned_mps[1],
            s.vel_ned_mps[2],
            s.pos_std_m[0],
            s.pos_std_m[1],
            s.pos_std_m[2],
            s.vel_std_mps[0],
            s.vel_std_mps[1],
            s.vel_std_mps[2],
            s.course_rad.unwrap_or(f64::NAN)
        )?;
        if full_covariance {
            write!(
                w,
                ",{},{},{}",
                s.velocity_covariance_offdiag[0],
                s.velocity_covariance_offdiag[1],
                s.velocity_covariance_offdiag[2]
            )?;
        }
        if independent_heading {
            write!(w, ",{}", s.independent_heading_rad.unwrap_or(f64::NAN))?;
        }
        writeln!(w)?;
    }
    Ok(())
}

fn read_rows(path: &Path, cols: usize) -> Result<Vec<Vec<f64>>> {
    read_rows_allowed(path, &[cols])
}

fn read_rows_allowed(path: &Path, columns: &[usize]) -> Result<Vec<Vec<f64>>> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 || line.trim().is_empty() {
            continue;
        }
        let row = line
            .split(',')
            .map(|part| {
                let trimmed = part.trim();
                if trimmed.eq_ignore_ascii_case("nan") {
                    Ok(f64::NAN)
                } else {
                    trimmed.parse::<f64>().with_context(|| {
                        format!(
                            "failed to parse numeric field in {}: {}",
                            path.display(),
                            line
                        )
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if !columns.contains(&row.len()) {
            bail!(
                "{} expected one of {columns:?} columns per row",
                path.display()
            );
        }
        out.push(row);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GNSS_BASE_HEADER: &str = "t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps";
    const GNSS_BASE_ROW: &str = "1,43,-79,120,0,0,0,3,3,5,0.5,0.6,0.7";

    #[test]
    fn legacy_course_never_supplies_a_stationary_heading_prior() {
        for (columns, values, course) in [
            ("", "", None),
            (",heading_rad", ",0", Some(0.0)),
            (",course_rad", ",-2.36", Some(-2.36)),
            (
                ",heading_rad,vel_cov_ne_m2ps2,vel_cov_nd_m2ps2,vel_cov_ed_m2ps2",
                ",1.4,0.04,0,0",
                Some(1.4),
            ),
        ] {
            let csv = format!("{GNSS_BASE_HEADER}{columns}\n{GNSS_BASE_ROW}{values}\n");
            let samples = parse_gnss_csv_text(&csv, "legacy.csv").unwrap();
            assert_eq!(samples[0].course_rad, course);
            assert_eq!(samples[0].independent_heading_rad, None);
            assert_eq!(fusion_gnss_sample(samples[0]).heading_rad, None);
        }
    }

    #[test]
    fn independent_heading_is_selected_by_name_and_preserves_absence() {
        // This has the same column count as a legacy course file. The header,
        // rather than the count or a finite angle, establishes its meaning.
        let csv = format!(
            "{GNSS_BASE_HEADER},independent_heading_rad\n\
             {GNSS_BASE_ROW},0\n{GNSS_BASE_ROW},NaN\n"
        );
        let samples = parse_gnss_csv_text(&csv, "independent.csv").unwrap();
        assert_eq!(samples[0].course_rad, None);
        assert_eq!(fusion_gnss_sample(samples[0]).heading_rad, Some(0.0));
        assert_eq!(fusion_gnss_sample(samples[1]).heading_rad, None);

        let csv = format!(
            "{GNSS_BASE_HEADER},independent_heading_rad,heading_rad,vel_cov_ne_m2ps2,vel_cov_nd_m2ps2,vel_cov_ed_m2ps2\n\
             {GNSS_BASE_ROW},1.25,-2.36,0.04,0,0\n"
        );
        let sample = parse_gnss_csv_text(&csv, "independent.csv").unwrap()[0];
        assert_eq!(sample.course_rad, Some(-2.36));
        let receiver = fusion_gnss_sample(sample);
        assert_eq!(receiver.heading_rad, Some(1.25));
        assert_eq!(receiver.velocity_covariance_ned.unwrap()[(0, 1)], 0.04);

        // Two angle columns that both claim course would be ambiguous.
        let duplicate = format!("{GNSS_BASE_HEADER},heading_rad,course_rad\n{GNSS_BASE_ROW},0,1\n");
        assert!(parse_gnss_csv_text(&duplicate, "duplicate.csv").is_err());
    }

    #[test]
    fn exported_independent_heading_round_trips_without_changing_legacy_course() {
        let csv = format!("{GNSS_BASE_HEADER},heading_rad\n{GNSS_BASE_ROW},-2.36\n");
        let mut sample = parse_gnss_csv_text(&csv, "legacy.csv").unwrap()[0];
        let path = std::env::temp_dir().join(format!(
            "navigation-independent-heading-{}.csv",
            std::process::id()
        ));
        write_gnss_csv(&path, &[sample]).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            !text
                .lines()
                .next()
                .unwrap()
                .contains("independent_heading_rad")
        );
        sample.independent_heading_rad = Some(1.25);
        sample.velocity_covariance_offdiag = [0.04, 0., 0.];
        write_gnss_csv(&path, &[sample]).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let restored = parse_gnss_csv_text(&text, "exported.csv").unwrap()[0];
        assert_eq!(restored.course_rad, sample.course_rad);
        assert_eq!(
            restored.independent_heading_rad,
            sample.independent_heading_rad
        );
        assert_eq!(
            restored.velocity_covariance_offdiag,
            sample.velocity_covariance_offdiag
        );
    }

    #[test]
    fn generic_receiver_schema_preserves_horizontal_covariance_and_missing_speed() {
        let row = [
            1.0,
            37.0,
            -122.0,
            15.0,
            3.0,
            4.0,
            f64::NAN,
            1.0,
            1.0,
            2.0,
            0.5,
            0.7,
            f64::NAN,
            f64::NAN,
            0.04,
            0.0,
            0.0,
        ];
        let sample = GenericGnssSample::from_numeric_row(&row).unwrap();
        let receiver = fusion_gnss_sample(sample);
        assert_eq!(
            receiver.velocity_mode,
            sensor_fusion::VelocityMode::Horizontal
        );
        assert!(receiver.vel_ned_mps.z.is_nan());
        let covariance = receiver.velocity_covariance_ned.unwrap();
        assert_eq!(covariance.to_rows()[0], [0.25, 0.04, 0.0]);
        assert_eq!(covariance[(1, 0)], 0.04);
        assert_eq!(covariance.to_rows()[2], [0.0; 3]);
        let path =
            std::env::temp_dir().join(format!("navigation-covariance-{}.csv", std::process::id()));
        write_gnss_csv(&path, &[sample]).unwrap();
        let decoded = read_rows_allowed(&path, &[14, 17]).unwrap();
        std::fs::remove_file(path).unwrap();
        let restored =
            fusion_gnss_sample(GenericGnssSample::from_numeric_row(&decoded[0]).unwrap());
        assert_eq!(restored.velocity_mode, receiver.velocity_mode);
        assert_eq!(
            restored.velocity_covariance_ned,
            receiver.velocity_covariance_ned
        );

        let mut missing = sample;
        missing.vel_ned_mps = [f64::NAN; 3];
        missing.vel_std_mps = [f64::NAN; 3];
        let receiver = fusion_gnss_sample(missing);
        assert_eq!(
            receiver.velocity_mode,
            sensor_fusion::VelocityMode::Unavailable
        );
        assert!(
            receiver.vel_ned_mps.as_vector().as_slice()[..2]
                .iter()
                .all(|value| value.is_nan())
        );
    }

    #[test]
    fn reference_motion_all_zero_rows_are_missing_samples() {
        let samples = parse_reference_motion_csv_text(
            "t_s,wx_radps,wy_radps,wz_radps,ax_mps2,ay_mps2,az_mps2\n\
             0.0,0,0,0,0,0,0\n\
             0.1,0,0,0.2,1.0,0,0\n",
            "test reference_motion.csv",
        )
        .unwrap();

        assert_eq!(samples.len(), 2);
        assert!(samples[0].gyro_car_radps.iter().all(|v| v.is_nan()));
        assert!(samples[0].accel_car_mps2.iter().all(|v| v.is_nan()));
        assert_eq!(samples[1].gyro_car_radps, [0.0, 0.0, 0.2]);
        assert_eq!(samples[1].accel_car_mps2, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn reference_motion_validity_columns_mask_individual_axes() {
        let samples = parse_reference_motion_csv_text(
            "t_s,wx_radps,wy_radps,wz_radps,ax_mps2,ay_mps2,az_mps2,wx_valid,wy_valid,wz_valid,ax_valid,ay_valid,az_valid\n\
             0.0,1,2,3,4,5,6,1,0,1,0,1,1\n",
            "test reference_motion.csv",
        )
        .unwrap();

        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].gyro_car_radps[0], 1.0);
        assert!(samples[0].gyro_car_radps[1].is_nan());
        assert_eq!(samples[0].gyro_car_radps[2], 3.0);
        assert!(samples[0].accel_car_mps2[0].is_nan());
        assert_eq!(samples[0].accel_car_mps2[1], 5.0);
        assert_eq!(samples[0].accel_car_mps2[2], 6.0);
    }
}
