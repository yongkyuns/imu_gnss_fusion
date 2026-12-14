//! Opt-in host timing of presentation queries; run with `--release`.
//! These measurements are not a microcontroller execution-time qualification.
use sensor_fusion::navigation::NominalState;
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::geodetic::{self, Car, Ned, Rotation, Sensor, Vector3};
use sensor_fusion::{Config, SensorFusion};
use std::hint::black_box;
use std::time::Instant;

fn measure<T>(name: &str, mut query: impl FnMut() -> T) {
    const COUNT: usize = 20_000;
    for _ in 0..100 {
        black_box(query());
    }
    let mut timings = [0.0_f64; 5];
    for time in &mut timings {
        let start = Instant::now();
        for _ in 0..COUNT {
            black_box(query());
        }
        *time = start.elapsed().as_secs_f64() * 1e6 / COUNT as f64;
    }
    timings.sort_by(f64::total_cmp);
    println!(
        "{name},{:.6},{:.6},{:.6}",
        timings[0], timings[2], timings[4]
    );
}

#[allow(clippy::assertions_on_constants)] // Guard only the explicitly run host profile.
fn main() {
    assert!(!cfg!(debug_assertions), "run this profile with --release");
    let config = Config::default();
    let q_en = geodetic::ned_to_ecef(0.75, -1.38).unwrap();
    let q_nc = Rotation::<Ned, Car>::new([0.8, 0.1, -0.2, 0.5]).unwrap();
    let q_cs = Rotation::<Car, Sensor>::new([0.7, -0.4, 0.1, 0.2]).unwrap();
    let state = NominalState {
        x_e: geodetic::geodetic_to_ecef(0.75, -1.38, 100.0).unwrap(),
        v_e: q_en.rotate(Vector3::from_array([10.0, -2.0, 0.1])),
        q_es: q_en.compose(&q_nc).compose(&q_cs),
        b_f: Vector3::from_array([0.01, -0.02, 0.03]),
        b_omega: Vector3::from_array([0.001, -0.002, 0.003]),
        q_cs,
        delay_s: 0.005,
        height_m: 1.0,
        rear_distance_m: 1.5,
    };
    let prior = Udu::from_diagonal(config.initialization.prior_std.map(|x| x * x)).unwrap();
    let fusion = SensorFusion::from_prior(config, state, prior, 0.0).unwrap();
    println!("query,min_us,median_us,max_us");
    measure("motion", || black_box(&fusion).motion());
    measure("full_solution", || black_box(&fusion).solution());
    measure("health", || black_box(&fusion).health());
}
