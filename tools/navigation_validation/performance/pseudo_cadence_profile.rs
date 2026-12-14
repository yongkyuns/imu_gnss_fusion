//! Matched host CPU-time fixture for pseudo-observation accumulation.
//! The adjacent profile_pseudo_cadence.py builds the same source against both
//! revisions. This is a cost comparison, not a trajectory-accuracy test.
use sensor_fusion::navigation::math::{self, Car, Ned, Rotation, Sensor, Vector3};
use sensor_fusion::navigation::prediction::{self, ImuInput, Prediction};
use sensor_fusion::navigation::{
    ConstraintValidity, GnssObservation, ImuInterval, MeasurementCovariance, NavigationFilter,
    NominalState, Observations, VelocityProjection,
};
use sensor_fusion::{Config, GnssSample, ImuSample, SensorFusion, VelocityMode};
use stack_algebra::{Udu, Vector};
use std::{hint::black_box, time::Instant};
#[repr(C)]
struct Timespec {
    seconds: std::ffi::c_long,
    nanoseconds: std::ffi::c_long,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, out: *mut Timespec) -> i32;
}
fn cpu() -> f64 {
    let mut t = Timespec {
        seconds: 0,
        nanoseconds: 0,
    };
    assert_eq!(unsafe { clock_gettime(2, &mut t) }, 0);
    t.seconds as f64 + t.nanoseconds as f64 * 1e-9
}
#[derive(Clone, Copy)]
struct Event {
    interval: ImuInterval,
    gnss: GnssObservation,
    sample: GnssSample,
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|argument| argument == "sizes") {
        println!("type,bytes");
        println!(
            "NavigationFilter,{}",
            std::mem::size_of::<NavigationFilter>()
        );
        println!("SensorFusion,{}", std::mem::size_of::<SensorFusion>());
        println!("NominalState,{}", std::mem::size_of::<NominalState>());
        println!("Udu21,{}", std::mem::size_of::<Udu<21>>());
        println!("Config,{}", std::mem::size_of::<Config>());
        #[cfg(feature = "cadence")]
        println!(
            "RuntimeJointFactor,{}",
            std::mem::size_of::<sensor_fusion::navigation::estimation::JointFactor<89, 25>>()
        );
        #[cfg(not(feature = "cadence"))]
        println!(
            "RuntimeJointFactor,{}",
            std::mem::size_of::<sensor_fusion::navigation::estimation::JointFactor<65>>()
        );
        return;
    }
    let mode = &args[1];
    let turn: bool = args[2].parse().unwrap();
    let phase: usize = args[3].parse().unwrap();
    let stride: u16 = args[4].parse().unwrap();
    let count: usize = args[5].parse().unwrap();
    let mut config = Config::default();
    config.timing.buffer_latency_s = 0.;
    #[cfg(feature = "cadence")]
    {
        config.filter.pseudo_measurement_stride = core::num::NonZeroU16::new(stride).unwrap();
    }
    #[cfg(not(feature = "cadence"))]
    {
        assert_eq!(stride, 1);
    }
    let q_en = math::ned_to_ecef(0., 0.).unwrap();
    let state = NominalState {
        x_e: math::geodetic_to_ecef(0., 0., 0.).unwrap(),
        v_e: Vector3::new(0., 0., 0.),
        q_es: q_en.compose(&Rotation::<Ned, Sensor>::identity()),
        b_f: Vector3::new(0., 0., 0.),
        b_omega: Vector3::new(0., 0., 0.),
        q_cs: Rotation::<Car, Sensor>::identity(),
        delay_s: 0.005,
        height_m: 0.,
        rear_distance_m: 0.,
    };
    let prior = Udu::from_diagonal(config.initialization.prior_std.map(|x| x * x)).unwrap();
    let covariance =
        MeasurementCovariance::diagonal(Vector::from_array([1., 1., 1., 0.04, 0.04, 0.04]))
            .unwrap();
    let valid = ConstraintValidity {
        rear_axle: true,
        gyro_turn: true,
    };
    let mut truth = state;
    let mut events = Vec::with_capacity(count + 100);
    for i in 0..count + 100 {
        let start = i as f64 * 0.01;
        let end = (i + 1) as f64 * 0.01;
        let input = ImuInput {
            specific_force: truth
                .q_es
                .inverse()
                .rotate(-prediction::gravity(truth.x_e).0),
            angular_rate: truth.q_es.inverse().rotate(math::EARTH_RATE)
                + Vector3::new(0., 0., if turn { 0.2 } else { 0. }),
        };
        let prediction = Prediction::new(&truth, input, 0.01).unwrap();
        let fix = prediction.dense(0.005).unwrap().state;
        truth = prediction.end;
        let lla = math::ecef_to_geodetic(fix.x_e).unwrap();
        let measured_frame = math::ned_to_ecef(lla[0], lla[1]).unwrap();
        let gnss = GnssObservation {
            stamp_s: end,
            position_e: fix.x_e,
            velocity_e: fix.v_e,
            velocity_projection: VelocityProjection::Ecef,
            covariance,
        };
        let sample = GnssSample {
            t_s: end,
            lat_deg: lla[0].to_degrees(),
            lon_deg: lla[1].to_degrees(),
            height_m: lla[2],
            vel_ned_mps: measured_frame.inverse().rotate(fix.v_e),
            velocity_mode: VelocityMode::ThreeDimensional,
            pos_std_m: Vector::from_array([1.; 3]),
            vel_std_mps: Vector::from_array([0.2; 3]),
            velocity_covariance_ned: None,
            heading_rad: None,
        };
        events.push(Event {
            interval: ImuInterval {
                start_s: start,
                end_s: end,
                input,
            },
            gnss,
            sample,
        });
    }
    let mut accepted = 0usize;
    let mut timing_rejected = 0usize;
    let wall = Instant::now();
    let started = cpu();
    if mode == "core" {
        let mut filter = NavigationFilter::new(config.filter, state, prior, 0.).unwrap();
        for (i, event) in events[..count].iter().enumerate() {
            let report = filter
                .step(
                    black_box(event.interval),
                    Observations {
                        gnss: ((i + 1) % 10 == phase).then_some(event.gnss),
                        constraints: valid,
                    },
                )
                .unwrap();
            accepted += report.diagnostics.accepted_rows as usize;
            timing_rejected += usize::from(report.timing_rejected);
        }
        black_box(filter.state());
    } else {
        let mut filter = SensorFusion::from_prior(config, state, prior, 0.).unwrap();
        for (i, event) in events[..count].iter().enumerate() {
            if (i + 1) % 10 == phase {
                let update = filter.process_gnss(black_box(event.sample));
                assert_eq!(update.error, None);
            }
            let input = event.interval.input;
            let update = filter.process_imu_with_constraints(
                black_box(ImuSample {
                    t_s: event.interval.end_s,
                    gyro_radps: input.angular_rate,
                    accel_mps2: input.specific_force,
                }),
                valid,
            );
            assert_eq!(update.error, None);
            let report = filter.diagnostics().unwrap();
            accepted += report.diagnostics.accepted_rows as usize;
            timing_rejected += usize::from(report.timing_rejected);
        }
        black_box(filter.motion());
    }
    let elapsed = (cpu() - started) * 1e6 / count as f64;
    let wall = wall.elapsed().as_secs_f64() * 1e6 / count as f64;
    println!(
        "{mode},{turn},{phase},{stride},{count},{elapsed:.6},{wall:.6},{accepted},{timing_rejected}"
    );
}
