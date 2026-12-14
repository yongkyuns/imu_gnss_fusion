//! Matched WebAssembly arithmetic timing without the UI or input parsing.
//! Build the example for wasm32-unknown-unknown, then run profile_wasm.mjs.
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::math::{self, Car, Ecef, Ned, Rotation, Sensor, Vector3};
use sensor_fusion::navigation::prediction::{self, ImuInput};
use sensor_fusion::navigation::{
    ConstraintValidity, GnssObservation, ImuInterval, MeasurementCovariance, NavigationFilter,
    NominalState, Observations, VelocityProjection,
};
use sensor_fusion::{Config, SensorFusion};
use std::hint::black_box;

fn fixture() -> (Config, NominalState, Udu<21>, ImuInput) {
    let config = Config::default();
    let q_en = math::ned_to_ecef(0.75, -1.38).unwrap();
    let mount = Rotation::<Car, Sensor>::new([0.9, 0.1, -0.2, 0.3]).unwrap();
    let state = NominalState {
        x_e: math::geodetic_to_ecef(0.75, -1.38, 100.0).unwrap(),
        v_e: Vector3::new([0.0; 3]),
        q_es: q_en
            .compose(&Rotation::<Ned, Car>::identity())
            .compose(&mount),
        b_f: Vector3::new([0.0; 3]),
        b_omega: Vector3::new([0.0; 3]),
        q_cs: mount,
        delay_s: 0.005,
        height_m: 0.0,
        rear_distance_m: 0.0,
    };
    let raw = ImuInput {
        specific_force: state
            .q_es
            .inverse()
            .rotate(Vector3::<Ecef>::new(
                prediction::gravity(state.x_e.components).0.map(|x| -x),
            ))
            .components,
        angular_rate: state
            .q_es
            .inverse()
            .rotate(Vector3::new(math::EARTH_RATE))
            .components,
    };
    let prior = Udu::from_diagonal(config.initialization.prior_std.map(|x| x * x)).unwrap();
    (config, state, prior, raw)
}

#[unsafe(no_mangle)]
pub extern "C" fn profile_core(count: u32, aided: u32) -> f32 {
    let (config, state, prior, raw) = fixture();
    let mut filter = NavigationFilter::new(config.filter, state, prior, 0.0).unwrap();
    let receiver = MeasurementCovariance::diagonal([1.0, 1.0, 1.0, 0.04, 0.04, 0.04]).unwrap();
    for step in 0..count {
        let start_s = filter.epoch_s();
        let event = ImuInterval {
            start_s,
            end_s: start_s + 0.01,
            input: raw,
        };
        let gnss = (aided != 0 && step % 10 == 0).then_some(GnssObservation {
            stamp_s: event.end_s,
            position_e: state.x_e.components,
            velocity_e: [0.0; 3],
            velocity_projection: VelocityProjection::Ecef,
            covariance: receiver,
        });
        black_box(
            filter
                .step(
                    black_box(event),
                    black_box(Observations {
                        gnss,
                        constraints: ConstraintValidity {
                            rear_axle: aided != 0,
                            gyro_turn: aided != 0,
                        },
                    }),
                )
                .unwrap(),
        );
    }
    black_box(filter.covariance().pivots()[0]) + black_box(filter.state().v_e.components[0])
}

#[unsafe(no_mangle)]
pub extern "C" fn profile_output(count: u32, full: u32) -> f32 {
    let (config, state, prior, _) = fixture();
    let fusion = SensorFusion::from_prior(config, state, prior, 0.0).unwrap();
    let mut checksum = 0.0;
    for _ in 0..count {
        if full != 0 {
            let output = black_box(black_box(&fusion).solution().unwrap());
            checksum += output.covariance[0][0];
        } else {
            checksum += black_box(black_box(&fusion).health())
                .metrics
                .attitude_sigma_max_deg;
        }
    }
    checksum
}
