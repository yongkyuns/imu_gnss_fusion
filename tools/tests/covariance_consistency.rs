//! Seeded Monte Carlo smoke gate. Tight statistical qualification uses larger
//! campaigns; these broad bounds detect scale/frame/correlation regressions.
use fusion_tools::eval::consistency::{ConsistencyConfig, GaussMarkovNhcSettings, run_campaign};
use sensor_fusion::navigation::state::ErrorIndex;

#[test]
#[ignore = "Monte Carlo production-filter campaign; run in release mode in CI"]
fn production_covariance_campaign_detects_noise_mismatch() {
    let cases = [
        "stationary",
        "figure_eight",
        "gnss_correlated",
        "bias_random_walk",
    ];
    let matched = run_campaign(ConsistencyConfig {
        runs: 32,
        cases: cases.iter().map(|s| (*s).into()).collect(),
        ..ConsistencyConfig::default()
    })
    .unwrap();
    matched
        .write(std::path::Path::new("../target/covariance-smoke/matched"))
        .unwrap();
    for case in &matched.cases {
        assert_eq!(
            case.completed_runs, 32,
            "{:?}: {:?}",
            case.scenario, case.failures
        );
        assert_eq!(case.timing_rejections, 0);
        for point in &case.checkpoints {
            assert_eq!(point.state.valid_runs, 32);
            assert_eq!(point.missing_runs, 0);
            let ratio = point.state.full_state.normalized_mean_nees.unwrap();
            assert!(
                (0.55..1.65).contains(&ratio),
                "{:?} t={} NEES/n={ratio}",
                case.scenario,
                point.epoch_s
            );
            // Aggregate NEES can conceal an individually miscalibrated state.
            // These are deliberately broad smoke bounds for 32 independent seeds.
            for coordinate in &point.state.coordinates {
                let second_moment = coordinate.mean_squared_normalized_error.unwrap();
                assert!(
                    (0.25..2.5).contains(&second_moment),
                    "{:?} t={} coordinate {} normalized second moment={second_moment}",
                    case.scenario,
                    point.epoch_s,
                    coordinate.coordinate
                );
            }
        }
    }
    let bad = run_campaign(ConsistencyConfig {
        runs: 32,
        cases: vec!["understated_imu".into()],
        ..ConsistencyConfig::default()
    })
    .unwrap();
    let corrected = run_campaign(ConsistencyConfig {
        runs: 32,
        cases: vec!["understated_imu".into()],
        assumed_imu_noise_scale: 2.0,
        ..ConsistencyConfig::default()
    })
    .unwrap();
    bad.write(std::path::Path::new(
        "../target/covariance-smoke/understated",
    ))
    .unwrap();
    corrected
        .write(std::path::Path::new("../target/covariance-smoke/corrected"))
        .unwrap();
    let bad_nees = bad.cases[0]
        .checkpoints
        .last()
        .unwrap()
        .state
        .full_state
        .normalized_mean_nees
        .unwrap();
    let corrected_nees = corrected.cases[0]
        .checkpoints
        .last()
        .unwrap()
        .state
        .full_state
        .normalized_mean_nees
        .unwrap();
    assert!(
        bad_nees > corrected_nees * 1.5,
        "positive control must detect understated noise: bad={bad_nees}, corrected={corrected_nees}"
    );
    assert!((0.55..1.65).contains(&corrected_nees));
    assert!(bad.cases[0].failures.is_empty() && corrected.cases[0].failures.is_empty());

    // A quiet transverse gyro signal must not falsely improve an installed
    // height that the profile explicitly treats as uncertain but unestimated.
    let considered = run_campaign(ConsistencyConfig {
        runs: 32,
        cases: vec!["understated_imu".into()],
        assumed_imu_noise_scale: 2.0,
        estimate_antenna_height: false,
        ..ConsistencyConfig::default()
    })
    .unwrap();
    considered
        .write(std::path::Path::new(
            "../target/covariance-smoke/considered-height",
        ))
        .unwrap();
    let points = &considered.cases[0].checkpoints;
    let initial = &points[0].state.coordinates[19];
    let final_height = &points.last().unwrap().state.coordinates[19];
    assert!((initial.mean_error.unwrap() - final_height.mean_error.unwrap()).abs() < 1e-7);
    assert!(
        (initial.predicted_rms_uncertainty.unwrap()
            - final_height.predicted_rms_uncertainty.unwrap())
        .abs()
            < 1e-7
    );

    // Automatic startup must initialize from sensor input and contribute to
    // the final ensemble checkpoint. The streaming tests cover late fixes.
    let startup = run_campaign(ConsistencyConfig {
        runs: 1,
        first_seed: 52,
        cases: vec!["startup".into()],
        ..ConsistencyConfig::default()
    })
    .unwrap();
    startup
        .write(std::path::Path::new("../target/covariance-smoke/startup"))
        .unwrap();
    let case = &startup.cases[0];
    assert_eq!(case.completed_runs, 1, "{:?}", case.failures);
    assert_eq!(case.checkpoints.last().unwrap().state.valid_runs, 1);
    assert!(case.startup_events[0].events.final_navigation_available);
    assert!(
        case.startup_events[0]
            .events
            .initialization_epoch_s
            .is_some()
    );
}

#[test]
#[ignore = "Monte Carlo NHC model-mismatch campaign; run in release mode in CI"]
fn covariance_detects_invalid_rear_axle_constraints() {
    let settings = ConsistencyConfig {
        runs: 32,
        covariance_stride: 5,
        cases: vec!["mild_slip".into(), "turn_slip".into()],
        ..ConsistencyConfig::default()
    };
    let constrained = run_campaign(settings.clone()).unwrap();
    let withheld = run_campaign(ConsistencyConfig {
        disable_rear_axle: true,
        ..settings
    })
    .unwrap();
    constrained
        .write(std::path::Path::new(
            "../target/covariance-smoke/nhc-invalid",
        ))
        .unwrap();
    withheld
        .write(std::path::Path::new(
            "../target/covariance-smoke/nhc-withheld",
        ))
        .unwrap();
    for ((bad, qualified), coordinate) in constrained
        .cases
        .iter()
        .zip(&withheld.cases)
        .zip([ErrorIndex::MOUNT + 2, ErrorIndex::REAR_DISTANCE])
    {
        for case in [bad, qualified] {
            assert_eq!(case.completed_runs, 32, "{:?}", case.failures);
            assert_eq!(case.timing_rejections, 0);
            assert_eq!(case.checkpoints.last().unwrap().state.valid_runs, 32);
        }
        let bad = &bad.checkpoints.last().unwrap().state.coordinates[coordinate];
        let qualified = &qualified.checkpoints.last().unwrap().state.coordinates[coordinate];
        assert!(bad.coverage_95.observed_probability.unwrap() < 0.65);
        assert!(qualified.coverage_95.observed_probability.unwrap() > 0.80);
    }
}

#[test]
#[ignore = "Monte Carlo adaptive NHC sensitivity; run in release mode in CI"]
fn adaptive_nhc_reduces_axis_specific_overconfidence() {
    let settings = ConsistencyConfig {
        runs: 32,
        covariance_stride: 5,
        cases: vec!["mild_slip".into(), "pitch_mismatch".into()],
        ..ConsistencyConfig::default()
    };
    let fixed = run_campaign(settings.clone()).unwrap();
    for (axis, coordinate) in [(0, ErrorIndex::MOUNT + 2), (1, ErrorIndex::MOUNT + 1)] {
        let mut adaptive = [false; 2];
        adaptive[axis] = true;
        let report = run_campaign(ConsistencyConfig {
            adaptive_rear_axle: adaptive,
            cases: vec![settings.cases[axis].clone()],
            ..settings.clone()
        })
        .unwrap();
        let original = &fixed.cases[axis];
        let adapted = &report.cases[0];
        assert_eq!(adapted.completed_runs, 32, "{:?}", adapted.failures);
        let baseline = original.nhc_weights.as_ref().unwrap();
        let weighted = adapted.nhc_weights.as_ref().unwrap();
        assert!(weighted.rms_sigma_mps[axis] > baseline.rms_sigma_mps[axis]);
        assert_eq!(
            weighted.rms_sigma_mps[1 - axis],
            baseline.rms_sigma_mps[1 - axis]
        );
        let normalized_error = |case: &fusion_tools::eval::consistency::CaseReport| {
            case.checkpoints.last().unwrap().state.coordinates[coordinate]
                .mean_squared_normalized_error
                .unwrap()
        };
        assert!(normalized_error(adapted) < normalized_error(original) * 0.7);
    }
}

#[test]
#[ignore = "Monte Carlo colored rear-velocity covariance; run in release mode in CI"]
fn gauss_markov_nhc_improves_colored_motion_covariance() {
    let settings = ConsistencyConfig {
        runs: 32,
        first_seed: 30001,
        covariance_stride: 5,
        cases: vec!["colored_nhc".into(), "colored_nhc_outage".into()],
        ..ConsistencyConfig::default()
    };
    let fixed = run_campaign(settings.clone()).unwrap();
    // Keep the original 0.01 m/s white remainder and nominal gyro noise.
    let colored = run_campaign(ConsistencyConfig {
        gauss_markov_nhc: Some(GaussMarkovNhcSettings::default()),
        ..settings.clone()
    })
    .unwrap();
    colored
        .write(std::path::Path::new(
            "../target/covariance-smoke/gauss-markov-nhc",
        ))
        .unwrap();
    for (baseline, model) in fixed.cases.iter().zip(&colored.cases) {
        assert_eq!(model.completed_runs, 32, "{:?}", model.failures);
        for point in &model.checkpoints {
            assert_eq!(point.state.valid_runs, 32);
            assert_eq!(point.augmented_nhc.as_ref().unwrap().valid_runs, 32);
            for coordinate in &point.state.coordinates {
                assert!(
                    (0.25..2.5).contains(&coordinate.mean_squared_normalized_error.unwrap()),
                    "{:?} {} coordinate {}",
                    model.scenario,
                    point.epoch_s,
                    coordinate.coordinate
                );
            }
        }
        let final_nees = |case: &fusion_tools::eval::consistency::CaseReport| {
            case.checkpoints
                .last()
                .unwrap()
                .state
                .full_state
                .normalized_mean_nees
                .unwrap()
        };
        assert!((final_nees(model) - 1.).abs() < (final_nees(baseline) - 1.).abs());
    }
    let position_nees_before_reacquisition =
        |case: &fusion_tools::eval::consistency::CaseReport| {
            case.checkpoints
                .iter()
                .find(|point| point.epoch_s == 150.)
                .unwrap()
                .state
                .blocks[0]
                .normalized_mean_nees
                .unwrap()
        };
    assert!(
        (position_nees_before_reacquisition(&colored.cases[1]) - 1.).abs()
            < (position_nees_before_reacquisition(&fixed.cases[1]) - 1.).abs()
    );

    // Regression for the two rotational gauge resets and the noisy short
    // gyro fit. Compare the same simulated outage at the same white remainder.
    let additive = run_campaign(ConsistencyConfig {
        cases: vec!["colored_nhc_outage".into()],
        gauss_markov_nhc: Some(GaussMarkovNhcSettings {
            transport_residual_error: false,
            transport_velocity_error: false,
            historical_rate_fit: false,
            ..GaussMarkovNhcSettings::default()
        }),
        ..settings
    })
    .unwrap();
    let normalized_error = |case: &fusion_tools::eval::consistency::CaseReport,
                            coordinate: usize| {
        case.checkpoints
            .iter()
            .find(|point| point.epoch_s == 150.)
            .unwrap()
            .state
            .coordinates[coordinate]
            .mean_squared_normalized_error
            .unwrap()
    };
    for (coordinate, factor) in [
        (ErrorIndex::MOUNT, 0.8),
        (ErrorIndex::GYRO_CORRECTION + 2, 0.9),
    ] {
        let original = normalized_error(&additive.cases[0], coordinate);
        let corrected = normalized_error(&colored.cases[1], coordinate);
        assert!(
            corrected < factor * original,
            "coordinate {coordinate}: additive={original}, corrected={corrected}"
        );
    }

    // The instantaneous noisy geometry derivative learns a false distance
    // during straight driving. Separate the derivative from the current gyro
    // without weakening the NHC covariance or changing the physical inputs.
    let geometry = ConsistencyConfig {
        runs: 32,
        first_seed: 30001,
        covariance_stride: 5,
        cases: vec!["straight_constraints".into(), "vehicle_constraints".into()],
        ..ConsistencyConfig::default()
    };
    let raw = run_campaign(ConsistencyConfig {
        gauss_markov_nhc: Some(GaussMarkovNhcSettings {
            independent_distance_sensitivity: false,
            conditional_mount_sensitivity: false,
            transport_residual_error: false,
            transport_velocity_error: false,
            historical_rate_fit: false,
            ..GaussMarkovNhcSettings::default()
        }),
        ..geometry.clone()
    })
    .unwrap();
    let corrected = run_campaign(ConsistencyConfig {
        gauss_markov_nhc: Some(GaussMarkovNhcSettings::default()),
        ..geometry
    })
    .unwrap();
    let rear = |case: &fusion_tools::eval::consistency::CaseReport| {
        assert_eq!(case.completed_runs, 32, "{:?}", case.failures);
        case.checkpoints.last().unwrap().state.coordinates[ErrorIndex::REAR_DISTANCE].clone()
    };
    let straight = rear(&corrected.cases[0]);
    assert!(rear(&raw.cases[0]).mean_error.unwrap() > 0.5);
    assert!(straight.mean_error.unwrap().abs() < 0.1);
    assert!((straight.predicted_rms_uncertainty.unwrap() - 0.3).abs() < 0.03);
    let turning = rear(&corrected.cases[1]);
    assert!(turning.mean_error.unwrap().abs() < 0.1);
    assert!(turning.rmse.unwrap() < 0.2);
    assert!(turning.predicted_rms_uncertainty.unwrap() < 0.2);

    // An absolute GNSS-only reacquisition has no body-frame velocity gauge.
    // The rotational NHC reset must not change its additive velocity update.
    let gnss_only = ConsistencyConfig {
        runs: 1,
        first_seed: 80001,
        covariance_stride: 5,
        cases: vec!["outage_120".into()],
        gauss_markov_nhc: Some(GaussMarkovNhcSettings::default()),
        ..ConsistencyConfig::default()
    };
    let automatic = run_campaign(gnss_only.clone()).unwrap();
    let additive = run_campaign(ConsistencyConfig {
        gauss_markov_nhc: Some(GaussMarkovNhcSettings {
            transport_velocity_error: false,
            transport_mount_speed_error: false,
            physical_speed_forecast: false,
            ..GaussMarkovNhcSettings::default()
        }),
        ..gnss_only
    })
    .unwrap();
    assert_eq!(automatic.cases[0].completed_runs, 1);
    assert_eq!(additive.cases[0].completed_runs, 1);
    for (point, reference) in automatic.cases[0]
        .checkpoints
        .iter()
        .zip(&additive.cases[0].checkpoints)
    {
        for (coordinate, expected) in point
            .state
            .coordinates
            .iter()
            .zip(&reference.state.coordinates)
        {
            assert_eq!(coordinate.mean_error, expected.mean_error);
            assert_eq!(
                coordinate.predicted_rms_uncertainty,
                expected.predicted_rms_uncertainty
            );
        }
    }
}

#[test]
#[ignore = "Monte Carlo NHC cadence regression; run in release mode in CI"]
fn gauss_markov_nhc_covariance_is_consistent_at_different_cadences() {
    let settings = ConsistencyConfig {
        runs: 32,
        first_seed: 80001,
        covariance_stride: 5,
        cases: vec!["colored_nhc_outage".into()],
        gauss_markov_nhc: Some(GaussMarkovNhcSettings::default()),
        ..ConsistencyConfig::default()
    };
    let previous = run_campaign(ConsistencyConfig {
        pseudo_stride: 2,
        gauss_markov_nhc: Some(GaussMarkovNhcSettings {
            fixed_white_intensity: false,
            transport_mount_speed_error: false,
            stable_rate_fit: false,
            physical_speed_forecast: false,
            ..GaussMarkovNhcSettings::default()
        }),
        ..settings.clone()
    })
    .unwrap();
    let second_moment = |case: &fusion_tools::eval::consistency::CaseReport, coordinate: usize| {
        case.checkpoints
            .iter()
            .find(|point| point.epoch_s == 150.)
            .unwrap()
            .state
            .coordinates[coordinate]
            .mean_squared_normalized_error
            .unwrap()
    };
    for stride in [10, 5, 2] {
        let corrected = run_campaign(ConsistencyConfig {
            pseudo_stride: stride,
            ..settings.clone()
        })
        .unwrap();
        let case = &corrected.cases[0];
        assert_eq!(case.completed_runs, 32, "{:?}", case.failures);
        for point in &case.checkpoints {
            assert_eq!(point.state.valid_runs, 32);
            for coordinate in &point.state.coordinates {
                let moment = coordinate.mean_squared_normalized_error.unwrap();
                assert!(
                    (0.25..2.5).contains(&moment),
                    "stride={stride}, epoch={}, coordinate={}, normalized moment={moment}",
                    point.epoch_s,
                    coordinate.coordinate
                );
            }
        }
        if stride == 2 {
            for coordinate in [ErrorIndex::MOUNT + 2, ErrorIndex::REAR_DISTANCE] {
                let before = second_moment(&previous.cases[0], coordinate);
                let after = second_moment(case, coordinate);
                assert!(
                    after < before * 0.8,
                    "coordinate {coordinate}: {before} -> {after}"
                );
            }
        }
    }
    // This control distinguishes the geometric correction from the white
    // remainder's cadence convention. The latter is zero at every rate.
    let zero = run_campaign(ConsistencyConfig {
        pseudo_stride: 2,
        gauss_markov_nhc: Some(GaussMarkovNhcSettings {
            white_std_mps: 0.,
            ..GaussMarkovNhcSettings::default()
        }),
        ..settings
    })
    .unwrap();
    assert_eq!(zero.cases[0].completed_runs, 32);
    assert!((0.25..1.8).contains(&second_moment(&zero.cases[0], ErrorIndex::MOUNT + 2)));
}
