//! Accumulated pseudo observations at a fixed physical IMU sampling rate.
use core::num::NonZeroU16;
use sensor_fusion::Config;
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::math::{
    self, Car, EARTH_RATE, Ned, Position, Rotation, Sensor, Vector3,
};
use sensor_fusion::navigation::measurement::Geometry;
use sensor_fusion::navigation::prediction::{self, ImuInput, Prediction};
use sensor_fusion::navigation::state::NominalState;
use sensor_fusion::navigation::{
    CalibrationPolicy, ConstraintValidity, FilterConfig, FilterError, GnssObservation, ImuInterval,
    InnovationGates, MeasurementCovariance, NavigationFilter, NoiseModel, Observations, Phase,
    SpectralDensity, VelocityProjection,
};
use stack_algebra::{Matrix, Vector};
use std::collections::BTreeMap;

const TURN: ConstraintValidity = ConstraintValidity {
    rear_axle: false,
    gyro_turn: true,
};
const BOTH: ConstraintValidity = ConstraintValidity {
    rear_axle: true,
    gyro_turn: true,
};

fn configuration(stride: u16) -> FilterConfig {
    FilterConfig {
        noise: NoiseModel {
            imu: SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap(),
            bias_clock: SpectralDensity::diagonal(Vector::from_array([0.; 7])).unwrap(),
            rear_axle: SpectralDensity::diagonal(Vector::from_array([0.04; 2])).unwrap(),
            gyro_turn: SpectralDensity::diagonal(Vector::from_array([4e-6; 2])).unwrap(),
        },
        geometry: Geometry::default(),
        gates: InnovationGates::probability_999(),
        calibration: CalibrationPolicy::estimate_all(),
        pseudo_measurement_stride: NonZeroU16::new(stride).unwrap(),
        max_interval_s: 0.2,
    }
}

fn stationary() -> (NominalState, ImuInput) {
    let mut values = [0.; 23];
    values[0] = 6_378_137.;
    values[6] = 1.;
    values[16] = 1.;
    let state = NominalState::from_array(values).unwrap();
    let raw = ImuInput {
        specific_force: Vector3::from_vector((-prediction::gravity(state.x_e).0).into_vector()),
        angular_rate: Vector3::from_vector(EARTH_RATE.into_vector()),
    };
    (state, raw)
}

fn turn_filter(stride: u16) -> (NavigationFilter, ImuInput) {
    let (state, mut raw) = stationary();
    raw.angular_rate[2] += 0.4;
    let mut variances = [0.; 21];
    variances[15..17].fill(0.04);
    (
        NavigationFilter::new(
            configuration(stride),
            state,
            Udu::from_diagonal(Vector::from_array(variances)).unwrap(),
            0.,
        )
        .unwrap(),
        raw,
    )
}

fn interval(filter: &NavigationFilter, input: ImuInput) -> ImuInterval {
    ImuInterval {
        start_s: filter.epoch_s(),
        end_s: filter.epoch_s() + 0.01,
        input,
    }
}

fn constraints(valid: ConstraintValidity) -> Observations {
    Observations {
        gnss: None,
        constraints: valid,
    }
}

fn assert_same_outcome(actual: &NavigationFilter, expected: &NavigationFilter) {
    assert_eq!(actual.state(), expected.state());
    assert_eq!(actual.epoch_s(), expected.epoch_s());
    assert_eq!(
        actual.covariance().to_covariance(),
        expected.covariance().to_covariance()
    );
}

fn fixture() -> BTreeMap<String, Vec<f64>> {
    include_str!("../../tools/navigation_validation/multirate_reference.csv")
        .lines()
        .skip(1)
        .map(|line| {
            let mut fields = line.split(',');
            assert_eq!(fields.next(), Some("0"));
            let name = fields.next().unwrap().to_owned();
            let rows: usize = fields.next().unwrap().parse().unwrap();
            let columns: usize = fields.next().unwrap().parse().unwrap();
            let values: Vec<f64> = fields.map(|field| field.parse().unwrap()).collect();
            assert_eq!(values.len(), rows * columns);
            (name, values)
        })
        .collect()
}

fn assert_covariance(actual: &Matrix<21, 21>, expected: &[f64]) {
    for row in 0..21 {
        for column in 0..21 {
            let scale = (expected[row * 21 + row] * expected[column * 21 + column]).sqrt();
            let difference = (f64::from(actual[(row, column)]) - expected[row * 21 + column]).abs();
            assert!(
                difference <= 5e-5 * scale + 1e-12,
                "covariance[{row},{column}]: difference={difference}, scale={scale}"
            );
        }
    }
}

#[test]
fn accumulated_observation_with_middle_gnss_matches_symbolic_reference() {
    let data = fixture();
    let get = |name: &str| data.get(name).unwrap().as_slice();
    let state = NominalState::from_array(get("initial_state").try_into().unwrap()).unwrap();
    let matrix6 = |name: &str| Matrix::<6, 6>::from_fn(|r, c| get(name)[r * 6 + c] as f32);
    let mut config = configuration(get("stride")[0] as u16);
    config.noise = NoiseModel {
        imu: SpectralDensity::correlated(matrix6("imu_intensity")).unwrap(),
        bias_clock: SpectralDensity::correlated(Matrix::<7, 7>::from_fn(|r, c| {
            get("bias_clock_intensity")[r * 7 + c] as f32
        }))
        .unwrap(),
        rear_axle: SpectralDensity::diagonal(Vector::from_fn(|r, _| {
            get("nhc_intensity")[r] as f32
        }))
        .unwrap(),
        gyro_turn: SpectralDensity::diagonal(Vector::from_fn(|r, _| {
            get("turn_intensity")[r] as f32
        }))
        .unwrap(),
    };
    config.geometry = Geometry {
        antenna_fixed_car: Vector3::from_array(core::array::from_fn(|i| get("geometry")[i] as f32)),
        rear_fixed_car: Vector3::from_array(core::array::from_fn(|i| {
            get("geometry")[3 + i] as f32
        })),
    };
    config.calibration.time_offset = false;
    config.gates = InnovationGates {
        gnss_position: 1e6,
        gnss_velocity: 1e6,
        gnss_horizontal_velocity: 1e6,
        rear_axle: 1e6,
        gyro_turn: 1e6,
    };
    let prior = Vector::from_fn(|r, _| get("prior_variances")[r] as f32);
    let mut filter =
        NavigationFilter::new(config, state, Udu::from_diagonal(prior).unwrap(), 0.).unwrap();
    filter.set_phase(Phase::Navigation);
    for step in 0..3 {
        let values = &get("inputs")[step * 6..(step + 1) * 6];
        let raw = ImuInput {
            specific_force: Vector3::from_array(core::array::from_fn(|i| values[i] as f32)),
            angular_rate: Vector3::from_array(core::array::from_fn(|i| values[3 + i] as f32)),
        };
        let mut observation = constraints(BOTH);
        if step == get("gnss_step")[0] as usize {
            let receiver = get("gnss_receiver_value");
            observation.gnss = Some(GnssObservation {
                stamp_s: filter.epoch_s() + get("gnss_epoch")[0] + f64::from(state.delay_s),
                position_e: Position::from_array(core::array::from_fn(|i| receiver[i])),
                velocity_e: Vector3::from_array(core::array::from_fn(|i| receiver[3 + i] as f32)),
                velocity_projection: VelocityProjection::Ecef,
                covariance: MeasurementCovariance::correlated(matrix6("receiver_covariance"))
                    .unwrap(),
            });
        }
        let report = filter.step(interval(&filter, raw), observation).unwrap();
        assert_eq!(report.diagnostics.accepted_rows, [0, 6, 4][step]);
        assert!(!report.timing_rejected);
        let expected_delta = get(&format!("step_{step}_correction"));
        for axis in 0..21 {
            let difference = (f64::from(report.correction[axis]) - expected_delta[axis]).abs();
            let tolerance = 3e-5 * get("prior_variances")[axis].sqrt() + 1e-8;
            assert!(
                difference <= tolerance,
                "step{step} correction[{axis}]: {difference} > {tolerance}"
            );
        }
        let expected_state = get(&format!("step_{step}_state"));
        for (axis, actual) in filter.state().to_array().into_iter().enumerate() {
            let tolerance = if axis < 3 {
                2e-5
            } else {
                2e-6 + 3e-6 * expected_state[axis].abs()
            };
            assert!(
                (actual - expected_state[axis]).abs() <= tolerance,
                "step{step} state[{axis}]: {actual} != {}",
                expected_state[axis]
            );
        }
        assert_covariance(
            &filter.covariance().to_covariance(),
            get(&format!("step_{step}_covariance")),
        );
    }
}

#[test]
fn fixed_raw_rate_preserves_turn_information_across_pseudo_strides() {
    let expected = 1. / (1. / 0.04 + 0.4_f64.powi(2) * 2. / 4e-6);
    for stride in [1, 2, 10, 20] {
        let (mut filter, raw) = turn_filter(stride);
        let mut corrections = 0;
        for sample in 0..200 {
            let report = filter
                .step(interval(&filter, raw), constraints(TURN))
                .unwrap();
            let due = (sample + 1) % usize::from(stride) == 0;
            assert_eq!(report.diagnostics.blocks[3].present, due);
            assert_eq!(report.diagnostics.blocks[3].accepted, due);
            assert_eq!(report.diagnostics.accepted_rows, if due { 2 } else { 0 });
            corrections += usize::from(due);
        }
        assert_eq!(corrections, 200 / usize::from(stride));
        for variance in &filter.covariance().variances().as_slice()[15..17] {
            assert!(
                (f64::from(*variance) - expected).abs() <= expected * 3e-4,
                "stride={stride}: variance={variance}, expected={expected}"
            );
        }
    }
}

#[test]
fn invalid_family_discards_only_its_own_pending_observation() {
    for invalid_rear in [true, false] {
        let (mut filter, raw) = turn_filter(3);
        let mut reference = filter.clone();
        let interrupted = ConstraintValidity {
            rear_axle: !invalid_rear,
            gyro_turn: invalid_rear,
        };
        for sample in 0..3 {
            let valid = if sample == 1 { interrupted } else { BOTH };
            let reference_valid = if sample < 2 { interrupted } else { BOTH };
            let result = filter
                .step(interval(&filter, raw), constraints(valid))
                .unwrap();
            let expected = reference
                .step(interval(&reference, raw), constraints(reference_valid))
                .unwrap();
            assert_eq!(
                result.diagnostics.accepted_rows,
                expected.diagnostics.accepted_rows
            );
            if sample == 2 {
                assert_eq!(result.diagnostics.accepted_rows, 4);
                assert_same_outcome(&filter, &reference);
            }
        }
    }
}

#[test]
fn failed_step_preserves_pending_information_and_cadence() {
    let (mut filter, raw) = turn_filter(3);
    filter
        .step(interval(&filter, raw), constraints(TURN))
        .unwrap();
    let mut reference = filter.clone();
    let event = interval(&filter, raw);
    assert_eq!(
        filter
            .step(
                ImuInterval {
                    end_s: event.start_s,
                    ..event
                },
                constraints(TURN)
            )
            .unwrap_err(),
        FilterError::InvalidEpoch
    );
    let mut nonfinite = raw;
    nonfinite.angular_rate[0] = f32::NAN;
    assert!(
        filter
            .step(
                ImuInterval {
                    input: nonfinite,
                    ..event
                },
                constraints(TURN)
            )
            .is_err()
    );
    assert_same_outcome(&filter, &reference);
    for due in [false, true] {
        let actual = filter
            .step(interval(&filter, raw), constraints(TURN))
            .unwrap();
        let expected = reference
            .step(interval(&reference, raw), constraints(TURN))
            .unwrap();
        assert_eq!(actual.diagnostics.blocks[3].present, due);
        assert_eq!(actual.correction, expected.correction);
        assert_same_outcome(&filter, &reference);
    }
}

#[test]
fn raw_prediction_rejects_unrepresentable_prior_without_committing() {
    let (mut state, _) = stationary();
    state.q_es = math::ned_to_ecef(0., 0.)
        .unwrap()
        .compose(&Rotation::<Ned, Sensor>::identity());
    let mut variances = [0.; 21];
    variances[6..9].fill(1e32);
    for stride in [1, 10] {
        for force in [1e10, 1e25] {
            let raw = ImuInput {
                specific_force: Vector3::new(force, 0., 0.),
                angular_rate: state.q_es.inverse().rotate(EARTH_RATE),
            };
            // Nominal propagation and its transition remain finite. The smaller
            // force overflows the transported row variances; the larger force
            // already overflows individual prior-factor coefficients.
            Prediction::new(&state, raw, 0.01).unwrap();
            let prior = Udu::from_diagonal(Vector::from_array(variances)).unwrap();
            let mut filter =
                NavigationFilter::new(configuration(stride), state, prior, 0.).unwrap();
            let before = filter.clone();
            let report = filter.step(interval(&filter, raw), Observations::default());
            assert!(
                matches!(report, Err(FilterError::Numerical(_))),
                "stride={stride}, force={force}: {report:?}"
            );
            assert_same_outcome(&filter, &before);
        }
    }
}

#[test]
fn timing_retry_between_pseudo_updates_retains_each_raw_interval_once() {
    let (mut state, mut raw) = stationary();
    state.v_e[0] = 10.;
    raw.angular_rate[2] += 0.4;
    let mut variances = [0.; 21];
    variances[15..17].fill(0.04);
    variances[18] = 0.0025;
    let mut filter = NavigationFilter::new(
        configuration(3),
        state,
        Udu::from_diagonal(Vector::from_array(variances)).unwrap(),
        0.,
    )
    .unwrap();
    filter
        .step(interval(&filter, raw), constraints(TURN))
        .unwrap();
    let mut reference = filter.clone();
    let event = interval(&filter, raw);
    let model = Prediction::new(filter.state(), raw, 0.01)
        .unwrap()
        .gnss_at(0.001, &Geometry::default())
        .unwrap();
    let fix = GnssObservation {
        stamp_s: event.start_s + 0.001,
        position_e: Position::from_array([model.value[0] - 0.3, model.value[1], model.value[2]]),
        velocity_e: Vector3::from_array(core::array::from_fn(|i| model.value[3 + i] as f32)),
        velocity_projection: VelocityProjection::Ecef,
        covariance: MeasurementCovariance::diagonal(Vector::from_array([
            0.0001, 0.0001, 0.0001, 0.01, 0.01, 0.01,
        ]))
        .unwrap(),
    };
    let report = filter
        .step(
            event,
            Observations {
                gnss: Some(fix),
                constraints: TURN,
            },
        )
        .unwrap();
    reference.step(event, constraints(TURN)).unwrap();
    assert!(report.timing_rejected);
    assert_eq!(report.diagnostics.accepted_rows, 0);
    assert_same_outcome(&filter, &reference);
    let actual = filter
        .step(interval(&filter, raw), constraints(TURN))
        .unwrap();
    let expected = reference
        .step(interval(&reference, raw), constraints(TURN))
        .unwrap();
    assert_eq!(actual.diagnostics.accepted_rows, 2);
    assert_eq!(actual.correction, expected.correction);
    assert_same_outcome(&filter, &reference);
}

#[test]
fn rejected_integral_is_consumed_before_the_next_window() {
    let (mut filter, raw) = turn_filter(3);
    let mut reference = filter.clone();
    let mut invalid_turn = raw;
    invalid_turn.angular_rate[0] += 1.;
    for sample in 0..3 {
        let report = filter
            .step(interval(&filter, invalid_turn), constraints(TURN))
            .unwrap();
        reference
            .step(interval(&reference, invalid_turn), Observations::default())
            .unwrap();
        if sample == 2 {
            assert!(report.diagnostics.blocks[3].present);
            assert!(!report.diagnostics.blocks[3].accepted);
        }
    }
    for sample in 0..3 {
        let actual = filter
            .step(interval(&filter, raw), constraints(TURN))
            .unwrap();
        let expected = reference
            .step(interval(&reference, raw), constraints(TURN))
            .unwrap();
        if sample == 2 {
            assert_eq!(actual.diagnostics.accepted_rows, 2);
            assert_eq!(actual.correction, expected.correction);
            assert_same_outcome(&filter, &reference);
        }
    }
}

#[test]
fn default_noise_stationary_accumulation_remains_finite_with_both_gnss_phases() {
    // The full physical profile matters: with seven latent drives and no
    // independent constraint noise in the process factor, zero-motion rows
    // triggered an UnrepresentableCovariance error in the f32 factorization.
    // Explicit validity here stresses that representation; automatic turn
    // qualification is a separate policy.
    let mut config = Config::default();
    config.filter.pseudo_measurement_stride = NonZeroU16::new(10).unwrap();
    let intensity = config.filter.noise.bias_clock.intensity();
    assert!((0..7).all(|axis| intensity[(axis, axis)] > 0.));
    let state = NominalState {
        x_e: math::geodetic_to_ecef(0., 0., 0.).unwrap(),
        v_e: Vector3::new(0., 0., 0.),
        q_es: math::ned_to_ecef(0., 0.)
            .unwrap()
            .compose(&Rotation::<Ned, Sensor>::identity()),
        b_f: Vector3::new(0., 0., 0.),
        b_omega: Vector3::new(0., 0., 0.),
        q_cs: Rotation::<Car, Sensor>::identity(),
        delay_s: 0.005,
        height_m: 0.,
        rear_distance_m: 0.,
    };
    let receiver =
        MeasurementCovariance::diagonal(Vector::from_array([1., 1., 1., 0.04, 0.04, 0.04]))
            .unwrap();
    for phase in [0, 5] {
        let prior = Udu::from_diagonal(config.initialization.prior_std.map(|x| x * x)).unwrap();
        let mut filter = NavigationFilter::new(config.filter, state, prior, 0.).unwrap();
        let mut truth = state;
        for sample in 0..2000 {
            let raw = ImuInput {
                specific_force: truth
                    .q_es
                    .inverse()
                    .rotate(-prediction::gravity(truth.x_e).0),
                angular_rate: truth.q_es.inverse().rotate(EARTH_RATE),
            };
            let prediction = Prediction::new(&truth, raw, 0.01).unwrap();
            let receiver_truth = prediction.dense(0.005).unwrap().state;
            truth = prediction.end;
            let event = ImuInterval {
                start_s: f64::from(sample) * 0.01,
                end_s: f64::from(sample + 1) * 0.01,
                input: raw,
            };
            let receiver_due = (sample + 1) % 10 == phase;
            let gnss = receiver_due.then_some(GnssObservation {
                stamp_s: event.end_s,
                position_e: receiver_truth.x_e,
                velocity_e: receiver_truth.v_e,
                velocity_projection: VelocityProjection::Ecef,
                covariance: receiver,
            });
            let report = filter
                .step(
                    event,
                    Observations {
                        gnss,
                        constraints: BOTH,
                    },
                )
                .unwrap_or_else(|error| panic!("phase={phase}, sample={sample}: {error:?}"));
            let expected_rows =
                if receiver_due { 6 } else { 0 } + if (sample + 1) % 10 == 0 { 4 } else { 0 };
            assert_eq!(report.diagnostics.accepted_rows, expected_rows);
            assert!(!report.timing_rejected);
            assert!(filter.state().to_array().iter().all(|x| x.is_finite()));
            assert!(
                filter
                    .covariance()
                    .variances()
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.)
            );
            let position_error = (0..3)
                .map(|axis| (filter.state().x_e[axis] - truth.x_e[axis]).powi(2))
                .sum::<f64>()
                .sqrt();
            let velocity_error = (0..3)
                .map(|axis| f64::from(filter.state().v_e[axis] - truth.v_e[axis]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                position_error < 0.02,
                "phase={phase}, sample={sample}: position error={position_error}"
            );
            assert!(
                velocity_error < 0.005,
                "phase={phase}, sample={sample}: velocity error={velocity_error}"
            );
        }
    }
}
