//! Host-only component timings; not a target execution-time qualification.
//!
//! Run with `cargo run -p sensor_fusion --release --example navigation_kernel_profile`.
//! An optional first argument sets the samples per run (default 5000).
//! Compare the same toolchain, profile, inputs and host; the CSV includes five
//! runs and their median. The gain-reporting conditioning API is measured here;
//! the runtime filter omits that unused gain and performs its reset in one factor.

use sensor_fusion::Config;
use sensor_fusion::navigation::covariance::{Factor, Udu};
use sensor_fusion::navigation::estimation::{self, JointFactor, MeasurementKind};
use sensor_fusion::navigation::geodetic::{Position, Vector, Vector3};
use sensor_fusion::navigation::initialization::alignment::MotionAlignment;
use sensor_fusion::navigation::measurement::Geometry;
use sensor_fusion::navigation::prediction::{ImuInput, Prediction};
use sensor_fusion::navigation::state::{NominalState, reset_jacobian};
use sensor_fusion::navigation::{
    GnssObservation, ImuInterval, MeasurementCovariance, VelocityProjection,
};
use std::hint::black_box;
use std::time::Instant;

fn factor() -> Factor<21, 65> {
    Factor::from_fn(|r, c| {
        if c == r {
            0.2 + 0.1 * r as f32
        } else if c < 21 && c > r {
            0.005 * (r + c + 1) as f32
        } else if (21..41).contains(&c) {
            0.003 * ((r * 7 + c) % 13) as f32
        } else {
            0.0
        }
    })
}

fn joint(rows: usize, columns: usize) -> JointFactor<65, 10> {
    let mut joint = JointFactor::zero();
    joint.error = factor();
    joint.rows = rows;
    joint.columns = columns;
    for r in 0..rows {
        for c in 0..columns {
            joint.observation[r][c] =
                joint.error[(r * 2 + 3) % 21][c] + 0.2 * joint.error[(r + 15) % 21][c];
        }
        joint.observation[r][columns - rows + r] += 0.1;
        joint.residual[r] = 0.01 * (r + 1) as f32;
        joint.kinds[r] = match r {
            0..=2 if rows == 10 => MeasurementKind::GnssPosition,
            3..=5 if rows == 10 => MeasurementKind::GnssVelocity,
            0..=1 | 6..=7 => MeasurementKind::RearAxleVelocity,
            _ => MeasurementKind::GyroTurn,
        };
    }
    joint
}

fn measure(label: &str, count: usize, mut run: impl FnMut()) {
    for _ in 0..count.min(100) {
        run();
    }
    let mut samples = [0.0_f64; 5];
    for (repeat, sample) in samples.iter_mut().enumerate() {
        let start = Instant::now();
        for _ in 0..count {
            run();
        }
        *sample = start.elapsed().as_secs_f64() * 1.0e6 / count as f64;
        println!("{label},{repeat},{count},{sample:.6}");
    }
    samples.sort_by(f64::total_cmp);
    println!("{label},median,{count},{:.6}", samples[2]);
}

#[allow(clippy::assertions_on_constants)]
fn main() {
    assert!(!cfg!(debug_assertions), "run this profile with --release");
    let count = std::env::args()
        .nth(1)
        .map_or(5000, |value| value.parse().expect("positive sample count"));
    assert!(count > 0);
    println!("operation,run,samples,microseconds_per_call");
    let mut values = [0.0; 23];
    values[0] = 6_378_137.0;
    values[3] = 15.0;
    values[6..10].copy_from_slice(&[0.8, 0.2, -0.3, 0.4]);
    values[16] = 1.0;
    values[21] = 1.5;
    values[22] = 2.0;
    let state = NominalState::from_array(values).unwrap();
    let input = ImuInput {
        specific_force: Vector3::from_array([0.15, 0.2, -9.8]),
        angular_rate: Vector3::from_array([0.01, 0.02, 0.1]),
    };
    measure("Prediction::new", count, || {
        black_box(Prediction::new(black_box(&state), black_box(input), black_box(0.01)).unwrap());
    });
    let prediction = Prediction::new(&state, input, 0.01).unwrap();
    measure("Prediction::dense", count, || {
        black_box(prediction.dense(black_box(0.004)).unwrap());
    });
    measure("Prediction::integrated_constraints", count, || {
        black_box(prediction.integrated_constraints(black_box(&Geometry::default())));
    });
    let first = GnssObservation {
        stamp_s: 0.0,
        position_e: Position::from_array([6_378_137.0, 0.0, 0.0]),
        velocity_e: Vector3::from_array([0.0; 3]),
        velocity_projection: VelocityProjection::Ecef,
        covariance: MeasurementCovariance::diagonal(Vector::from_array([1.0; 6])).unwrap(),
    };
    let config = Config::default();
    let mut startup = MotionAlignment::new(
        first,
        Vector3::from_array([-9.8, 0.0, 0.0]),
        Vector3::from_array([0.0, 0.0, 7.292115e-5]),
        1.0,
        &config,
    )
    .unwrap();
    measure("MotionAlignment::propagate", count.min(2000), || {
        let start = startup.epoch_s();
        startup
            .propagate(
                black_box(ImuInterval {
                    start_s: start,
                    end_s: start + 0.01,
                    input,
                }),
                black_box(0.010001),
                &config,
            )
            .unwrap();
        black_box(&startup);
    });
    let source = factor();
    measure("Udu::factor21x41", count, || {
        let mut work = black_box(source);
        let _ = black_box(Udu::<21>::from_factor_in_place(&mut work, 41).unwrap());
    });
    let mut source_copy = source;
    let covariance = Udu::<21>::from_factor_in_place(&mut source_copy, 41).unwrap();
    let mut delta = Vector::<21>::zeros();
    delta.as_mut_slice()[6..9].copy_from_slice(&[0.003, -0.002, 0.004]);
    delta.as_mut_slice()[15..18].copy_from_slice(&[-0.001, 0.005, 0.003]);
    let reset = reset_jacobian(&delta);
    measure("Udu::transform21", count, || {
        let _ = black_box(covariance.transform(black_box(&reset)).unwrap());
    });
    for rows in [0, 2, 4, 10] {
        let columns = if rows == 10 { 65 } else { 41 + rows };
        let original = joint(rows, columns);
        measure(&format!("condition{rows}"), count, || {
            let mut work = JointFactor::zero();
            work.error = original.error;
            work.observation = original.observation;
            work.residual = original.residual;
            work.kinds = original.kinds;
            work.rows = original.rows;
            work.columns = original.columns;
            black_box(
                estimation::condition(black_box(&mut work), [None; 4], &[false; 21]).unwrap(),
            );
        });
    }
}
