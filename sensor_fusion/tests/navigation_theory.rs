//! Compare production analytic derivatives with an independent SymPy oracle.
//! All allocations below are host-test fixture handling, never filter runtime.

use sensor_fusion::navigation::geodetic::{Position, Vector3};
use sensor_fusion::navigation::measurement::{self, Geometry, Model};
use sensor_fusion::navigation::prediction::{self, ImuInput, Prediction};
use sensor_fusion::navigation::state::NominalState;
use stack_algebra::{Factor, Matrix, Vector};
use std::collections::BTreeMap;

struct Fixture {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}

fn fixtures() -> BTreeMap<(usize, String), Fixture> {
    include_str!("../../tools/navigation_validation/symbolic_reference.csv")
        .lines()
        .skip(1)
        .map(|line| {
            let mut fields = line.split(',');
            let case = fields.next().unwrap().parse().unwrap();
            let name = fields.next().unwrap().to_owned();
            let rows = fields.next().unwrap().parse().unwrap();
            let columns = fields.next().unwrap().parse().unwrap();
            let values: Vec<f64> = fields.map(|value| value.parse().unwrap()).collect();
            assert_eq!(values.len(), rows * columns);
            (
                (case, name),
                Fixture {
                    rows,
                    columns,
                    values,
                },
            )
        })
        .collect()
}

fn close(label: &str, actual: impl IntoIterator<Item = f64>, expected: &[f64], abs: f64, rel: f64) {
    let actual: Vec<_> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
        let limit = abs + rel * want.abs();
        assert!(
            got.is_finite() && (got - want).abs() <= limit,
            "{label}[{i}]: runtime={got:.12e}, SymPy={want:.12e}, difference={:.3e}, limit={limit:.3e}",
            (got - want).abs()
        );
    }
}

// The committed symbolic fixtures serialize rows, while Matrix stores columns.
fn row_major<const R: usize, const C: usize>(
    matrix: &Matrix<R, C>,
) -> impl Iterator<Item = f64> + '_ {
    (0..R).flat_map(move |r| (0..C).map(move |c| f64::from(matrix[(r, c)])))
}

fn matrix<const R: usize, const C: usize>(
    label: &str,
    actual: &Matrix<R, C>,
    expected: &Fixture,
    abs: f64,
    rel: f64,
) {
    assert_eq!((expected.rows, expected.columns), (R, C));
    close(label, row_major(actual), &expected.values, abs, rel);
}

fn state_close(label: &str, actual: &NominalState, expected: &Fixture) {
    // A relative tolerance on a 6,400 km ECEF position would hide metre errors.
    close(
        label,
        actual.to_array()[..3].iter().copied(),
        &expected.values[..3],
        2e-5,
        0.,
    );
    close(
        label,
        actual.to_array()[3..].iter().copied(),
        &expected.values[3..],
        2e-6,
        3e-6,
    );
}

fn input(data: &[f64]) -> ImuInput {
    ImuInput {
        specific_force: Vector3::from_array(core::array::from_fn(|i| data[i] as f32)),
        angular_rate: Vector3::from_array(core::array::from_fn(|i| data[3 + i] as f32)),
    }
}

fn model_close<const M: usize>(label: &str, model: &Model<M>, value: &[f64], h: &[f64], d: &[f64]) {
    close(label, model.value.iter().copied(), value, 2e-5, 0.);
    close(label, row_major(&model.h), h, 3e-6, 4e-6);
    close(label, row_major(&model.d), d, 2e-7, 4e-6);
}

#[test]
fn single_precision_jacobians_match_independent_symbolic_derivatives() {
    let data = fixtures();
    for case in 0..6 {
        let get = |key: &str| &data[&(case, key.to_owned())];
        let state =
            NominalState::from_array(get("state").values.clone().try_into().unwrap()).unwrap();
        let raw = input(&get("input").values);
        let fixed = &get("geometry").values;
        let geometry = Geometry {
            antenna_fixed_car: Vector3::from_array(core::array::from_fn(|i| fixed[i] as f32)),
            rear_fixed_car: Vector3::from_array(core::array::from_fn(|i| fixed[3 + i] as f32)),
        };
        let dt = get("dt").values[0] as f32;
        let epoch = get("epoch").values[0] as f32;
        let step = Prediction::new(&state, raw, dt).unwrap();
        state_close("Heun state", &step.end, get("end"));
        matrix("Phi", &step.transition(), get("transition"), 2e-6, 3e-6);
        matrix(
            "B",
            &step.input_jacobian(),
            get("input_jacobian"),
            2e-8,
            4e-6,
        );

        let dense = step.dense(epoch).unwrap();
        state_close("dense state", &dense.state, get("dense"));
        matrix(
            "dense Phi",
            &dense.transition(),
            get("dense_transition"),
            2e-6,
            3e-6,
        );
        matrix(
            "dense B",
            &dense.input_jacobian(),
            get("dense_input_jacobian"),
            2e-8,
            4e-6,
        );
        close(
            "dense time derivative",
            dense.time_derivative.iter().copied().map(f64::from),
            &get("dense_time_derivative").values,
            3e-6,
            4e-6,
        );

        let values = &get("instantaneous_value").values;
        let h = &get("instantaneous_h").values;
        let d = &get("instantaneous_d").values;
        model_close(
            "antenna position",
            &measurement::antenna_position(&state, raw, &geometry),
            &values[..3],
            &h[..3 * 21],
            &d[..3 * 6],
        );
        model_close(
            "antenna velocity",
            &measurement::antenna_velocity(&state, raw, &geometry),
            &values[3..6],
            &h[3 * 21..6 * 21],
            &d[3 * 6..6 * 6],
        );
        model_close(
            "rear-axle velocity",
            &measurement::rear_axle_velocity(&state, raw, &geometry),
            &values[6..8],
            &h[6 * 21..8 * 21],
            &d[6 * 6..8 * 6],
        );
        model_close(
            "gyro turn",
            &measurement::gyro_turn(&state, raw, &geometry),
            &values[8..],
            &h[8 * 21..],
            &d[8 * 6..],
        );
        model_close(
            "initial gravity",
            &measurement::gravity_initialization(&state, raw.specific_force),
            &get("gravity_init").values,
            &get("gravity_init_h").values,
            &get("gravity_init_d").values,
        );

        let integrated = step.integrated_constraints(&geometry);
        close(
            "constraint integral",
            integrated.value.iter().copied(),
            &get("integral_value").values,
            2e-6,
            3e-6,
        );
        matrix(
            "constraint integral H",
            &integrated.h,
            get("integral_h"),
            2e-7,
            4e-6,
        );
        matrix(
            "constraint integral D",
            &integrated.d,
            get("integral_d"),
            2e-8,
            4e-6,
        );
        let gnss = step.gnss_at(epoch, &geometry).unwrap();
        model_close(
            "GNSS dense with clock",
            &gnss,
            &get("gnss_value").values,
            &get("gnss_h").values,
            &get("gnss_d").values,
        );

        let (gravity, gradient) = prediction::gravity(state.x_e);
        close(
            "gravity",
            gravity.as_vector().iter().copied().map(f64::from),
            &get("gravity").values,
            4e-6,
            0.,
        );
        // Fully f32 gravity is checked against a separate 105-point global
        // grid. Dimensioned bounds cover its roundoff without hiding these
        // small entries under the generic state-Jacobian tolerance.
        matrix(
            "gravity gradient",
            &gradient,
            get("gravity_gradient"),
            2e-12,
            0.,
        );
        matrix(
            "continuous A",
            &prediction::continuous_transition(&state, raw),
            get("continuous_transition"),
            2e-6,
            4e-6,
        );
        let correction =
            Vector::from_array(core::array::from_fn(|i| get("correction").values[i] as f32));
        matrix(
            "rotation reset",
            &sensor_fusion::navigation::state::reset_jacobian(&correction),
            get("reset"),
            1e-7,
            3e-6,
        );
    }
}

#[test]
fn single_precision_prediction_has_second_order_convergence_above_roundoff() {
    let data = fixtures();
    let get = |key: &str| &data[&(0, key.to_owned())];
    let initial =
        NominalState::from_array(get("state").values.clone().try_into().unwrap()).unwrap();
    let raw = input(&get("input").values);
    let reference = &get("continuous_1s").values;
    let mut errors = [0.; 3];
    for (index, count) in [5, 10, 20].into_iter().enumerate() {
        let mut state = initial;
        for _ in 0..count {
            state = Prediction::new(&state, raw, 1. / count as f32).unwrap().end;
        }
        errors[index] = (0..3)
            .map(|i| (f64::from(state.v_e[i]) - reference[3 + i]).powi(2))
            .sum::<f64>()
            .sqrt();
    }
    for i in 0..2 {
        let order = (errors[i] / errors[i + 1]).log2();
        assert!(
            (1.8..2.2).contains(&order),
            "f32 RK2 order {order}, errors {errors:?}"
        );
    }
}

#[test]
fn single_precision_gravity_matches_symbolic_world_grid() {
    let mut maximum_gravity_error = 0.0_f64;
    let mut maximum_gradient_error = 0.0_f64;
    let mut count = 0;
    for line in include_str!("../../tools/navigation_validation/gravity_world_grid.csv")
        .lines()
        .skip(1)
    {
        let values: Vec<f64> = line.split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(values.len(), 18);
        let (gravity, gradient) =
            prediction::gravity(Position::from_array([values[3], values[4], values[5]]));
        for i in 0..3 {
            maximum_gravity_error =
                maximum_gravity_error.max((f64::from(gravity[i]) - values[6 + i]).abs());
            for j in 0..3 {
                maximum_gradient_error = maximum_gradient_error
                    .max((f64::from(gradient[(i, j)]) - values[9 + 3 * i + j]).abs());
            }
        }
        count += 1;
    }
    assert_eq!(count, 105);
    println!(
        "105-point f32 gravity grid: max acceleration error={maximum_gravity_error:.3e} m/s², max gradient error={maximum_gradient_error:.3e} s^-2"
    );
    assert!(maximum_gravity_error < 4e-6);
    assert!(maximum_gradient_error < 2e-12);
}

#[test]
fn udu_preserves_small_directions_beside_large_single_precision_variances() {
    use sensor_fusion::navigation::covariance::Udu;
    // The independent factor carries information that a rounded dense P can lose.
    let factor = [
        [1e3_f32, 0., 0., 0.],
        [1e3, 1e-2, 0., 0.],
        [0., 0., 1e-3, 0.],
        [0., 0., 1e-3, 1e-7],
    ];
    let reference = factor;
    let mut factor = Factor::from_view(&Matrix::from_rows(factor));
    let ud = Udu::from_factor_in_place(&mut factor, 4).unwrap();
    assert!(ud.pivots().iter().all(|x| x.is_finite() && *x > 0.));
    let restored = ud.to_covariance();
    for i in 0..4 {
        for j in 0..4 {
            let expected: f64 = (0..4)
                .map(|k| f64::from(reference[i][k]) * f64::from(reference[j][k]))
                .sum();
            let error = (f64::from(restored[(i, j)]) - expected).abs();
            assert!(
                error <= 4e-7 * expected.abs().max(1e-14),
                "({i},{j}) {error}"
            );
        }
    }
    // Repeated orthogonal changes of coordinates must retain PSD without loading.
    let transform = [
        [0., 1., 0., 0.],
        [-1., 0., 0., 0.],
        [0., 0., 0., 1.],
        [0., 0., -1., 0.],
    ];
    let mut rotated = ud;
    for _ in 0..100 {
        rotated = rotated.transform(&Matrix::from_rows(transform)).unwrap();
        assert!(rotated.pivots().iter().all(|x| x.is_finite() && *x >= 0.));
    }
    for (expected, actual) in ud.variances().iter().zip(rotated.variances().iter()) {
        assert!((expected - actual).abs() <= 1e-4 * expected.abs());
    }
}

#[test]
fn full_conditioning_updates_correlated_unobserved_coordinates_and_retains_independent_uncertainty()
{
    use sensor_fusion::navigation::estimation::{JointFactor, MeasurementKind, condition};

    fn example(correlated: bool) -> JointFactor<4, 1> {
        let mut joint = JointFactor::zero();
        // x has variance1; tilt has variance1 and optional Cov(x,tilt)=0.8.
        // The independent height coordinate has variance2. The only physical
        // observation is y=tilt+noise, with noise variance0.25: H_x is zero.
        joint.error[0][0] = 1.;
        joint.error[15][0] = if correlated { 0.8 } else { 0. };
        joint.error[15][1] = if correlated { 0.6 } else { 1. };
        joint.error[19][2] = 2_f32.sqrt();
        joint.observation[0] = joint.error[15];
        joint.observation[0][3] = 0.5;
        joint.residual[0] = 1.;
        joint.kinds[0] = MeasurementKind::GyroTurn;
        joint.rows = 1;
        joint.columns = 4;
        joint
    }

    let full = condition(&mut example(true), [None; 4], &[false; 21]).unwrap();
    assert!((full.estimate.gain[(0, 0)] - 0.64).abs() < 2e-7);
    assert!((full.estimate.delta[0] - 0.64).abs() < 2e-7);
    assert!((full.estimate.delta[15] - 0.8).abs() < 2e-7);
    let covariance = full.estimate.covariance.to_covariance();
    for (row, column, expected) in [(0, 0, 0.488), (0, 15, 0.16), (15, 15, 0.2)] {
        assert!((covariance[(row, column)] - expected).abs() < 3e-7);
    }
    assert_eq!(full.estimate.delta[19], 0.);
    assert!((covariance[(19, 19)] - 2.).abs() < 5e-7);

    // Freezing a parameter is an explicit configuration choice, never inferred
    // from the observation's name. Its mean freezes but uncertainty remains.
    let mut considered = [false; 21];
    considered[0] = true;
    let held = condition(&mut example(true), [None; 4], &considered).unwrap();
    assert_eq!(held.estimate.delta[0], 0.);
    assert!((held.estimate.delta[15] - 0.8).abs() < 2e-7);
    let covariance = held.estimate.covariance.to_covariance();
    assert!((covariance[(0, 0)] - 1.).abs() < 2e-7);
    assert!((covariance[(0, 15)] - 0.16).abs() < 3e-7);
    assert!((covariance[(15, 15)] - 0.2).abs() < 3e-7);

    let independent = condition(&mut example(false), [None; 4], &[false; 21]).unwrap();
    assert_eq!(independent.estimate.delta[0], 0.);
    assert_eq!(independent.estimate.covariance.variances()[0], 1.);
    assert_eq!(independent.estimate.delta[19], 0.);
    assert!((independent.estimate.covariance.variances()[19] - 2.).abs() < 5e-7);
}

mod scenarios {
    use super::*;
    use sensor_fusion::navigation::covariance::Udu;
    use sensor_fusion::navigation::geodetic::{Car, EARTH_RATE, Rotation, Sensor};
    use sensor_fusion::navigation::{
        CalibrationPolicy, ConstraintValidity, FilterConfig, FilterError, GnssObservation,
        ImuInterval, InnovationGates, MeasurementCovariance, NavigationFilter, NoiseModel,
        Observations, Phase, SpectralDensity,
    };

    fn config() -> FilterConfig {
        FilterConfig {
            noise: NoiseModel {
                imu: SpectralDensity::diagonal(Vector::from_array([
                    0.01, 0.01, 0.01, 1e-6, 1e-6, 1e-6,
                ]))
                .unwrap(),
                bias_clock: SpectralDensity::diagonal(Vector::from_array([0.; 7])).unwrap(),
                rear_axle: SpectralDensity::diagonal(Vector::from_array([0.04; 2])).unwrap(),
                gyro_turn: SpectralDensity::diagonal(Vector::from_array([4e-6; 2])).unwrap(),
            },
            geometry: Geometry::default(),
            gates: InnovationGates::probability_999(),
            calibration: CalibrationPolicy::estimate_all(),
            #[cfg(feature = "schmidt-turn")]
            schmidt_turn: None,
            pseudo_measurement_stride: core::num::NonZeroU16::new(1).unwrap(),
            covariance_stride: core::num::NonZeroU16::MIN,
            max_interval_s: 0.2,
        }
    }

    fn stationary() -> (NominalState, ImuInput) {
        let mut values = [0.; 23];
        values[0] = 6_378_137.;
        values[6] = 1.;
        values[16] = 1.;
        let state = NominalState::from_array(values).unwrap();
        let input = ImuInput {
            specific_force: Vector3::from_vector((-prediction::gravity(state.x_e).0).into_vector()),
            angular_rate: Vector3::from_vector(EARTH_RATE.into_vector()),
        };
        (state, input)
    }

    fn prior() -> Udu<21> {
        let mut variances = [1e-6; 21];
        variances[..3].fill(4.);
        variances[3..6].fill(1.);
        variances[6..9].fill(1e-5);
        variances[15..18].fill(0.04);
        variances[18] = 0.01;
        variances[19..].fill(0.25);
        Udu::from_diagonal(Vector::from_array(variances)).unwrap()
    }

    fn interval(filter: &NavigationFilter, raw: ImuInput, dt: f64) -> ImuInterval {
        ImuInterval {
            start_s: filter.epoch_s(),
            end_s: filter.epoch_s() + dt,
            input: raw,
        }
    }

    #[test]
    fn prediction_preserves_correlated_calibration_covariance_against_dense_reference() {
        let data = fixtures();
        let standard_deviations = prior().pivots().map(f32::sqrt);
        let source = Factor::<21, 21>::from_fn(|row, column| {
            let coefficient = if column < row {
                0.
            } else if row == column {
                1.
            } else {
                0.02 * (((3 * row + column) % 9) as f32 - 4.)
            };
            standard_deviations[row] * coefficient
        });
        let p: [[f64; 21]; 21] = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                (0..21)
                    .map(|k| f64::from(source[i][k]) * f64::from(source[j][k]))
                    .sum()
            })
        });
        // Every calibration coordinate has covariance with evolving states.
        // Copying only a diagonal or dropping the last prior columns must fail.
        for calibration in &p[9..] {
            assert!(calibration[..9].iter().any(|&cross| cross != 0.));
        }
        let mut scratch = source;
        let prior = Udu::from_factor_in_place(&mut scratch, 21).unwrap();
        let noise_root: [[f64; 6]; 6] = core::array::from_fn(|row| {
            core::array::from_fn(|column| {
                let scale = if row < 3 { 0.1 } else { 0.001 };
                scale
                    * if column < row {
                        0.
                    } else if row == column {
                        1.
                    } else {
                        0.05 * (row + column + 1) as f64
                    }
            })
        });
        let q: [[f64; 6]; 6] = core::array::from_fn(|i| {
            core::array::from_fn(|j| (0..6).map(|k| noise_root[i][k] * noise_root[j][k]).sum())
        });
        let mut cfg = config();
        cfg.noise.imu =
            SpectralDensity::correlated(Matrix::from_fn(|i, j| q[i][j] as f32)).unwrap();
        // The helper's bias/clock intensity is zero, isolating the deterministic
        // prior transport and the covariance of the held physical IMU mean.
        for case in 0..6 {
            let get = |key: &str| &data[&(case, key.to_owned())].values;
            let state = NominalState::from_array(get("state").clone().try_into().unwrap()).unwrap();
            let raw = input(get("input"));
            let dt = get("dt")[0];
            // These f64 F/G values come from the committed independent symbolic
            // derivatives, not the production sparse transport being tested.
            let f = get("transition");
            let g = get("input_jacobian");
            let fp: [[f64; 21]; 21] = core::array::from_fn(|i| {
                core::array::from_fn(|j| (0..21).map(|k| f[i * 21 + k] * p[k][j]).sum())
            });
            let expected: [[f64; 21]; 21] = core::array::from_fn(|i| {
                core::array::from_fn(|j| {
                    let transported: f64 = (0..21).map(|k| fp[i][k] * f[j * 21 + k]).sum();
                    let driven: f64 = (0..6)
                        .map(|k| {
                            (0..6)
                                .map(|l| g[i * 6 + k] * q[k][l] * g[j * 6 + l])
                                .sum::<f64>()
                        })
                        .sum();
                    transported + driven / dt
                })
            });
            let mut filter = NavigationFilter::new(cfg, state, prior, 0.).unwrap();
            let report = filter
                .step(interval(&filter, raw, dt), Observations::default())
                .unwrap();
            assert_eq!(report.correction, Vector::zeros());
            let actual = filter.covariance().to_covariance();
            for i in 0..21 {
                for j in 0..21 {
                    let scale = (expected[i][i] * expected[j][j]).sqrt();
                    let error = (f64::from(actual[(i, j)]) - expected[i][j]).abs();
                    assert!(
                        error <= 5e-5 * scale + 1e-12,
                        "case {case} covariance[{i},{j}] error={error}, scale={scale}"
                    );
                }
            }
        }
    }

    #[test]
    fn outage_grows_uncertainty_and_gnss_restores_information_without_moving_truth() {
        let (state, raw) = stationary();
        // This scenario has surveyed, colocated geometry. Unknown antenna height
        // would correctly retain a position/height ambiguity at fixed attitude.
        let mut variances = prior().variances();
        variances.as_mut_slice()[19..].fill(0.);
        let mut filter =
            NavigationFilter::new(config(), state, Udu::from_diagonal(variances).unwrap(), 0.)
                .unwrap();
        filter.set_phase(Phase::Navigation);
        let initial = filter.covariance().variances();
        for _ in 0..100 {
            filter
                .step(interval(&filter, raw, 0.02), Observations::default())
                .unwrap();
        }
        let outage = filter.covariance().variances();
        for axis in 0..3 {
            assert!(outage[axis] > initial[axis] + 3.5);
            assert!(outage[3 + axis] > initial[3 + axis]);
        }
        let event = interval(&filter, raw, 0.02);
        let fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: event.end_s,
            position_e: state.x_e,
            velocity_e: Vector3::from_array([0.; 3]),
            covariance: MeasurementCovariance::diagonal(Vector::from_array([
                0.25, 0.25, 0.25, 0.04, 0.04, 0.04,
            ]))
            .unwrap(),
        };
        let report = filter
            .step(
                event,
                Observations {
                    gnss: Some(fix),
                    ..Observations::default()
                },
            )
            .unwrap();
        assert_eq!(report.diagnostics.accepted_mask() & 3, 3);
        let aided = filter.covariance().variances();
        for axis in 0..3 {
            assert!(aided[axis] < 0.3);
            assert!(aided[3 + axis] < 0.05);
            assert!((filter.state().x_e[axis] - state.x_e[axis]).abs() < 1e-4);
        }
    }

    #[test]
    fn turn_constraints_refine_tilt_and_condition_correlated_sensor_states() {
        let (mut state, mut raw) = stationary();
        state.q_cs = Rotation::<Car, Sensor>::new([1., 0.04, -0.03, 0.]).unwrap();
        state.height_m = 0.8;
        state.rear_distance_m = 1.7;
        raw.angular_rate[2] += 0.4;
        let mut filter = NavigationFilter::new(config(), state, prior(), 0.).unwrap();
        let constraints = ConstraintValidity {
            rear_axle: false,
            gyro_turn: true,
        };
        let initial_tilt =
            (state.q_cs.matrix()[(2, 0)].powi(2) + state.q_cs.matrix()[(2, 1)].powi(2)).sqrt();
        let mut sensor_attitude_corrected = false;
        let mut gyro_correction_updated = false;
        for _ in 0..150 {
            let event = interval(&filter, raw, 0.02);
            let report = filter
                .step(
                    event,
                    Observations {
                        gnss: None,
                        constraints,
                    },
                )
                .unwrap();
            assert!(report.diagnostics.blocks[3].accepted);
            sensor_attitude_corrected |=
                report.correction.as_slice()[6..9].iter().any(|x| *x != 0.);
            gyro_correction_updated |= report.correction.as_slice()[12..15]
                .iter()
                .any(|x| *x != 0.);
            // These length priors have neither a direct sensitivity nor a
            // covariance connection to this isolated turn-only experiment.
            assert_eq!(filter.state().height_m, 0.8);
            assert_eq!(filter.state().rear_distance_m, 1.7);
        }
        assert!(sensor_attitude_corrected);
        assert!(gyro_correction_updated);
        let mount = filter.state().q_cs.matrix();
        let final_tilt = (mount[(2, 0)].powi(2) + mount[(2, 1)].powi(2)).sqrt();
        assert!(
            final_tilt < initial_tilt * 0.05,
            "mount tilt {initial_tilt} -> {final_tilt}"
        );
    }

    #[test]
    fn straight_motion_does_not_identify_rear_axle_distance() {
        let (mut state, raw) = stationary();
        // Exact stationary zero-rate motion is an unexcited straight-motion case.
        state.rear_distance_m = 1.7;
        let mut cfg = config();
        cfg.noise.imu = SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap();
        let mut variances = [0.; 21];
        variances[20] = 0.25;
        let mut filter = NavigationFilter::new(
            cfg,
            state,
            Udu::from_diagonal(Vector::from_array(variances)).unwrap(),
            0.,
        )
        .unwrap();
        for _ in 0..50 {
            filter
                .step(
                    interval(&filter, raw, 0.02),
                    Observations {
                        gnss: None,
                        constraints: ConstraintValidity {
                            rear_axle: true,
                            gyro_turn: false,
                        },
                    },
                )
                .unwrap();
        }
        assert_eq!(filter.state().rear_distance_m, state.rear_distance_m);
        assert!((filter.covariance().variances()[20] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn known_trajectory_identifies_positive_clock_delay_with_correct_sign() {
        let (mut state, raw) = stationary();
        state.v_e[0] = 10.;
        let mut cfg = config();
        cfg.noise.imu = SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap();
        let mut variances = [0.; 21];
        variances[18] = 0.05_f32.powi(2);
        let mut filter = NavigationFilter::new(
            cfg,
            state,
            Udu::from_diagonal(Vector::from_array(variances)).unwrap(),
            0.,
        )
        .unwrap();
        let truth = Prediction::new(&state, raw, 0.1)
            .unwrap()
            .gnss_at(0.08, &Geometry::default())
            .unwrap();
        let fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: 0.1,
            position_e: Position::from_array(core::array::from_fn(|i| truth.value[i])),
            velocity_e: Vector3::from_array(core::array::from_fn(|i| truth.value[3 + i] as f32)),
            covariance: MeasurementCovariance::diagonal(Vector::from_array([
                0.0001, 0.0001, 0.0001, 0.01, 0.01, 0.01,
            ]))
            .unwrap(),
        };
        let report = filter
            .step(
                interval(&filter, raw, 0.1),
                Observations {
                    gnss: Some(fix),
                    ..Observations::default()
                },
            )
            .unwrap();
        assert!(!report.timing_rejected);
        assert!(
            (filter.state().delay_s - 0.02).abs() < 2e-4,
            "delay={}",
            filter.state().delay_s
        );
        assert!(filter.covariance().variances()[18] < variances[18] / 100.);
    }

    #[test]
    fn turn_constraint_information_depends_on_duration_not_sample_count() {
        let (state, mut raw) = stationary();
        raw.angular_rate[2] += 0.4;
        let mut cfg = config();
        cfg.noise.imu = SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap();
        let mut variances = [0.; 21];
        variances[15] = 0.04;
        variances[16] = 0.04;
        let duration = 2.;
        let expected = 1. / (1. / 0.04 + 0.4_f64.powi(2) * duration / 4e-6);
        for count in [20, 40, 80] {
            let mut filter = NavigationFilter::new(
                cfg,
                state,
                Udu::from_diagonal(Vector::from_array(variances)).unwrap(),
                0.,
            )
            .unwrap();
            for _ in 0..count {
                filter
                    .step(
                        interval(&filter, raw, duration / f64::from(count)),
                        Observations {
                            gnss: None,
                            constraints: ConstraintValidity {
                                rear_axle: false,
                                gyro_turn: true,
                            },
                        },
                    )
                    .unwrap();
            }
            for variance in &filter.covariance().variances().as_slice()[15..17] {
                assert!(
                    (f64::from(*variance) - expected).abs() < expected * 3e-4,
                    "{count} apertures: variance={variance}, expected={expected}"
                );
            }
        }
    }

    #[test]
    fn clock_drift_after_gnss_epoch_is_not_retroactively_observed() {
        let (mut state, raw) = stationary();
        state.v_e[0] = 10.;
        let mut cfg = config();
        cfg.noise.imu = SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap();
        let q = 0.004_f32;
        cfg.noise.bias_clock =
            SpectralDensity::diagonal(Vector::from_array([0., 0., 0., 0., 0., 0., q])).unwrap();
        let duration = 0.12_f32;
        let epoch = 0.041_f32;
        let pred = Prediction::new(&state, raw, duration).unwrap();
        let observation = pred.gnss_at(epoch, &Geometry::default()).unwrap();
        let receiver = [0.01_f32; 6];
        let fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: f64::from(epoch),
            position_e: Position::from_array(core::array::from_fn(|i| observation.value[i])),
            velocity_e: Vector3::from_array(core::array::from_fn(|i| {
                observation.value[3 + i] as f32
            })),
            covariance: MeasurementCovariance::diagonal(Vector::from_array(receiver)).unwrap(),
        };
        let mut filter = NavigationFilter::new(
            cfg,
            state,
            Udu::from_diagonal(Vector::from_array([0.; 21])).unwrap(),
            0.,
        )
        .unwrap();
        filter
            .step(
                interval(&filter, raw, f64::from(duration)),
                Observations {
                    gnss: Some(fix),
                    ..Observations::default()
                },
            )
            .unwrap();
        // At the acquisition time, clock variance qs is measured through -dh/dt.
        // The independent Brownian increment q(T-s) remains after that snapshot.
        let information: f64 = (0..6)
            .map(|i| f64::from(observation.h[(i, 18)]).powi(2) / f64::from(receiver[i]))
            .sum();
        let expected = f64::from(q) * f64::from(duration - epoch)
            + 1. / (1. / (f64::from(q) * f64::from(epoch)) + information);
        let actual = f64::from(filter.covariance().variances()[18]);
        assert!(
            (actual - expected).abs() < expected * 3e-5,
            "actual={actual}, expected={expected}"
        );
        assert!(actual >= f64::from(q) * f64::from(duration - epoch));
    }

    #[test]
    fn complete_joint_update_matches_independent_double_precision_reference() {
        let data = fixtures();
        let get = |key: &str| &data[&(0, key.to_owned())].values;
        let state = NominalState::from_array(get("state").clone().try_into().unwrap()).unwrap();
        let raw = input(get("input"));
        let fixed = get("geometry");
        let geometry = Geometry {
            antenna_fixed_car: Vector3::from_array(core::array::from_fn(|i| fixed[i] as f32)),
            rear_fixed_car: Vector3::from_array(core::array::from_fn(|i| fixed[3 + i] as f32)),
        };
        let matrix6 = |key: &str| Matrix::<6, 6>::from_fn(|r, c| get(key)[r * 6 + c] as f32);
        let matrix7 = |key: &str| Matrix::<7, 7>::from_fn(|r, c| get(key)[r * 7 + c] as f32);
        let mut calibration = CalibrationPolicy::estimate_all();
        calibration.time_offset = false;
        let cfg = FilterConfig {
            noise: NoiseModel {
                imu: SpectralDensity::correlated(matrix6("joint_imu_intensity")).unwrap(),
                bias_clock: SpectralDensity::correlated(matrix7("joint_bias_clock_intensity"))
                    .unwrap(),
                rear_axle: SpectralDensity::diagonal(Vector::from_array(core::array::from_fn(
                    |i| get("joint_nhc_intensity")[i] as f32,
                )))
                .unwrap(),
                gyro_turn: SpectralDensity::diagonal(Vector::from_array(core::array::from_fn(
                    |i| get("joint_turn_intensity")[i] as f32,
                )))
                .unwrap(),
            },
            geometry,
            // This checks algebra for general residuals, not motion qualification.
            gates: InnovationGates {
                gnss_position: 1e6,
                gnss_velocity: 1e6,
                gnss_horizontal_velocity: 1e6,
                rear_axle: 1e6,
                gyro_turn: 1e6,
            },
            calibration,
            #[cfg(feature = "schmidt-turn")]
            schmidt_turn: None,
            pseudo_measurement_stride: core::num::NonZeroU16::new(1).unwrap(),
            covariance_stride: core::num::NonZeroU16::MIN,
            max_interval_s: 0.2,
        };
        let prior_variances = core::array::from_fn(|i| get("joint_prior_variances")[i] as f32);
        let observed = get("joint_receiver_value");
        let fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: get("epoch")[0],
            position_e: Position::from_array(core::array::from_fn(|i| observed[i])),
            velocity_e: Vector3::from_array(core::array::from_fn(|i| observed[3 + i] as f32)),
            covariance: MeasurementCovariance::correlated(matrix6("joint_receiver_covariance"))
                .unwrap(),
        };
        let mut other_phase = None;
        for phase in [Phase::CoarseAlignment, Phase::Navigation] {
            let mut filter = NavigationFilter::new(
                cfg,
                state,
                Udu::from_diagonal(Vector::from_array(prior_variances)).unwrap(),
                0.,
            )
            .unwrap();
            filter.set_phase(phase);
            let report = filter
                .step(
                    interval(&filter, raw, get("dt")[0]),
                    Observations {
                        gnss: Some(fix),
                        constraints: ConstraintValidity {
                            rear_axle: true,
                            gyro_turn: true,
                        },
                    },
                )
                .unwrap();
            assert_eq!(report.diagnostics.accepted_rows, 10);
            assert!(!report.timing_rejected);
            let expected_delta = get("joint_full_correction");
            for i in 0..21 {
                let error = (f64::from(report.correction[i]) - expected_delta[i]).abs();
                let limit = 3e-5 * f64::from(prior_variances[i]).sqrt() + 1e-8;
                assert!(
                    error <= limit,
                    "{phase:?} correction[{i}] error={error}, limit={limit}"
                );
            }
            let expected = get("joint_full_covariance");
            let actual = filter.covariance().to_covariance();
            for i in 0..21 {
                for j in 0..21 {
                    let scale = (expected[i * 21 + i] * expected[j * 21 + j]).sqrt();
                    let error = (f64::from(actual[(i, j)]) - expected[i * 21 + j]).abs();
                    assert!(
                        error <= 5e-5 * scale + 1e-12,
                        "{phase:?} covariance[{i},{j}] error={error}, scale={scale}"
                    );
                }
            }
            let outcome = (*filter.state(), actual, report.correction);
            if let Some(previous) = other_phase {
                assert_eq!(outcome, previous, "phase must not alter conditioning");
            }
            other_phase = Some(outcome);
        }
    }

    #[test]
    fn rejected_gnss_leaves_prediction_and_bad_input_is_transactional() {
        let (state, raw) = stationary();
        let mut filter = NavigationFilter::new(config(), state, prior(), 0.).unwrap();
        let mut prediction_only = filter.clone();
        let event = interval(&filter, raw, 0.02);
        let fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: event.end_s,
            position_e: Position::from_vector(state.x_e.as_vector().map(|x| x + 100_000.)),
            velocity_e: Vector3::from_array([1000.; 3]),
            covariance: MeasurementCovariance::diagonal(Vector::from_array([0.01; 6])).unwrap(),
        };
        let report = filter
            .step(
                event,
                Observations {
                    gnss: Some(fix),
                    ..Observations::default()
                },
            )
            .unwrap();
        prediction_only
            .step(event, Observations::default())
            .unwrap();
        assert_eq!(report.diagnostics.rejected_mask() & 3, 3);
        assert_eq!(filter.state(), prediction_only.state());
        for (with_fix, without_fix) in filter
            .covariance()
            .variances()
            .iter()
            .zip(prediction_only.covariance().variances().iter())
        {
            assert!((with_fix - without_fix).abs() <= 2e-6 * without_fix.abs().max(1e-12));
        }
        let prior_state = *filter.state();
        let prior_factor = filter.covariance().to_covariance();
        let prior_epoch = filter.epoch_s();
        assert_eq!(
            filter.step(event, Observations::default()).unwrap_err(),
            FilterError::NonContiguousInterval
        );
        assert_eq!(filter.state(), &prior_state);
        assert_eq!(filter.covariance().to_covariance(), prior_factor);
        assert_eq!(filter.epoch_s(), prior_epoch);
    }

    #[test]
    fn unsupported_or_duplicate_gnss_never_reconditions_the_prior() {
        let (state, raw) = stationary();
        let mut filter = NavigationFilter::new(config(), state, prior(), 0.).unwrap();
        let event = interval(&filter, raw, 0.02);
        let mut fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: event.end_s + 1.,
            position_e: state.x_e,
            velocity_e: Vector3::from_array([0.; 3]),
            covariance: MeasurementCovariance::diagonal(Vector::from_array([0.1; 6])).unwrap(),
        };
        let original = filter.covariance().to_covariance();
        assert_eq!(
            filter
                .step(
                    event,
                    Observations {
                        gnss: Some(fix),
                        ..Observations::default()
                    }
                )
                .unwrap_err(),
            FilterError::ObservationOutsideInterval
        );
        assert_eq!(filter.state(), &state);
        assert_eq!(filter.epoch_s(), 0.);
        assert_eq!(filter.covariance().to_covariance(), original);
        fix.stamp_s = event.end_s;
        filter
            .step(
                event,
                Observations {
                    gnss: Some(fix),
                    ..Observations::default()
                },
            )
            .unwrap();
        let accepted = *filter.state();
        let accepted_covariance = filter.covariance().to_covariance();
        let next = interval(&filter, raw, 0.02);
        assert_eq!(
            filter
                .step(
                    next,
                    Observations {
                        gnss: Some(fix),
                        ..Observations::default()
                    }
                )
                .unwrap_err(),
            FilterError::DuplicateObservation
        );
        assert_eq!(filter.state(), &accepted);
        assert_eq!(filter.covariance().to_covariance(), accepted_covariance);
        assert_eq!(filter.epoch_s(), event.end_s);
    }

    #[test]
    fn clock_correction_can_exceed_the_aperture_without_changing_association() {
        let (mut state, raw) = stationary();
        state.v_e[0] = 10.;
        let mut cfg = config();
        cfg.noise.imu = SpectralDensity::diagonal(Vector::from_array([0.; 6])).unwrap();
        let mut variances = [0.; 21];
        variances[18] = 0.0025;
        let mut filter = NavigationFilter::new(
            cfg,
            state,
            Udu::from_diagonal(Vector::from_array(variances)).unwrap(),
            0.,
        )
        .unwrap();
        let event = interval(&filter, raw, 0.01);
        let observation = Prediction::new(&state, raw, 0.01)
            .unwrap()
            .gnss_at(0.01, &Geometry::default())
            .unwrap();
        let fix = GnssObservation {
            velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
            stamp_s: 0.01,
            // Requires roughly 30 ms extra delay, beyond the retained aperture.
            position_e: Position::from_array([
                observation.value[0] - 0.3,
                observation.value[1],
                observation.value[2],
            ]),
            velocity_e: Vector3::from_array(core::array::from_fn(|i| {
                observation.value[3 + i] as f32
            })),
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
                    ..Observations::default()
                },
            )
            .unwrap();
        assert!(!report.timing_rejected);
        assert_eq!(report.epoch_s, event.end_s);
        assert!((filter.state().delay_s - 0.03).abs() < 2e-4);
        assert!(filter.covariance().variances()[18] < variances[18] / 100.);

        // The new estimate exceeds the aperture duration. The next fix still
        // belongs to the next timestamp interval and can be conditioned there.
        let next = interval(&filter, raw, 0.01);
        let prediction = Prediction::new(filter.state(), raw, 0.01).unwrap();
        let expected = prediction.gnss_at(0.01, &Geometry::default()).unwrap();
        let next_fix = GnssObservation {
            stamp_s: next.end_s,
            position_e: Position::from_array(core::array::from_fn(|i| expected.value[i])),
            velocity_e: Vector3::from_array(core::array::from_fn(|i| expected.value[3 + i] as f32)),
            ..fix
        };
        let next_report = filter
            .step(
                next,
                Observations {
                    gnss: Some(next_fix),
                    ..Observations::default()
                },
            )
            .unwrap();
        assert_eq!(next_report.epoch_s, next.end_s);
        assert_eq!(next_report.diagnostics.accepted_rows, 6);
    }

    /// Run explicitly in release mode; host timings have no portable CI limit.
    #[test]
    #[ignore = "host release profile, not a hardware execution-time qualification"]
    #[allow(clippy::assertions_on_constants)] // Guard is evaluated only by an explicit run.
    fn profile_navigation_runtime() {
        use sensor_fusion::navigation::estimation::JointFactor;
        use std::hint::black_box;
        use std::mem::size_of;
        use std::time::Instant;
        assert!(
            !cfg!(debug_assertions),
            "run this measurement with --release"
        );
        println!("type,bytes");
        println!("NavigationFilter,{}", size_of::<NavigationFilter>());
        println!("SensorFusion,{}", size_of::<sensor_fusion::SensorFusion>());
        println!("NominalState,{}", size_of::<NominalState>());
        println!("Udu21,{}", size_of::<Udu<21>>());
        println!("FilterConfig,{}", size_of::<FilterConfig>());
        println!("Prediction,{}", size_of::<Prediction>());
        println!("JointFactor65,{}", size_of::<JointFactor<65, 10>>());
        let (mut state, raw) = stationary();
        state.delay_s = 0.005;
        let receiver =
            MeasurementCovariance::diagonal(Vector::from_array([1., 1., 1., 0.04, 0.04, 0.04]))
                .unwrap();
        for aided in [false, true] {
            let mut filter = NavigationFilter::new(config(), state, prior(), 0.).unwrap();
            filter.set_phase(Phase::Navigation);
            let start = Instant::now();
            let count = 2000;
            for step in 0..count {
                let event = interval(&filter, raw, 0.01);
                let gnss = if aided && step % 10 == 0 {
                    Some(GnssObservation {
                        velocity_projection: sensor_fusion::navigation::VelocityProjection::Ecef,
                        stamp_s: event.end_s,
                        position_e: state.x_e,
                        velocity_e: Vector3::from_array([0.; 3]),
                        covariance: receiver,
                    })
                } else {
                    None
                };
                let observations = Observations {
                    gnss,
                    constraints: ConstraintValidity {
                        rear_axle: aided,
                        gyro_turn: aided,
                    },
                };
                black_box(
                    filter
                        .step(black_box(event), black_box(observations))
                        .unwrap(),
                );
            }
            let micros = start.elapsed().as_secs_f64() * 1e6 / f64::from(count);
            println!(
                "host_profile,{},{} steps,{micros:.3} us/step",
                if aided {
                    "constraints+10HzGNSS"
                } else {
                    "prediction"
                },
                count
            );
            black_box(filter.state());
        }
    }
}
