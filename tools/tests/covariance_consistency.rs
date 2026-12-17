//! Seeded Monte Carlo smoke gate. Tight statistical qualification uses larger
//! campaigns; these broad bounds detect scale/frame/correlation regressions.
use fusion_tools::eval::consistency::{ConsistencyConfig, run_campaign};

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
