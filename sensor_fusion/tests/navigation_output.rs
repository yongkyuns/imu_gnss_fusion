//! Output projection checked independently with dense double-precision algebra.
use sensor_fusion::navigation::NominalState;
use sensor_fusion::navigation::covariance::Udu;
use sensor_fusion::navigation::geodetic::{self, Car, Ned, Rotation, Sensor, Vector3};
use sensor_fusion::{Config, SensorFusion};
use stack_algebra::Factor;

#[test]
fn output_keeps_correlated_sensor_mount_and_calibration_uncertainty() {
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
    let deviations = Config::default().initialization.prior_std;
    let mut sources = Factor::<21, 21>::from_fn(|r, c| {
        deviations[r]
            * if r == c {
                1.0
            } else {
                (((r * 7 + c * 11) % 19) as f32 - 9.0) * 0.015
            }
    });
    let prior = Udu::from_factor_in_place(&mut sources, 21).unwrap();
    let fusion = SensorFusion::from_prior(Config::default(), state, prior, 12.5).unwrap();
    let motion = fusion.motion().unwrap();
    let output = fusion.solution().unwrap();
    assert_eq!(motion.epoch_s, output.epoch_s);
    assert_eq!(motion.position_ned_m, output.position_ned_m);
    assert_eq!(motion.velocity_n, output.velocity_n);
    assert_eq!(motion.q_nc, output.q_nc);
    assert_eq!(motion.mount_q_cs, output.mount_q_cs);
    assert_eq!(
        motion.accelerometer_correction,
        output.accelerometer_correction
    );
    assert_eq!(motion.gyro_correction, output.gyro_correction);

    // Independent P=UDUᵀ and J P Jᵀ calculation. In particular, the car attitude
    // has correlated sensor-attitude and mounting contributions, not their
    // independent marginal sum. No production projection/factorization is used.
    let p: [[f64; 21]; 21] = core::array::from_fn(|r| {
        core::array::from_fn(|c| {
            (0..21)
                .map(|k| {
                    f64::from(prior.upper()[(r, k)])
                        * f64::from(prior.pivots()[k])
                        * f64::from(prior.upper()[(c, k)])
                })
                .sum()
        })
    });
    let lla = geodetic::ecef_to_geodetic(state.x_e).unwrap();
    let q_ne = geodetic::ned_to_ecef(lla[0], lla[1]).unwrap().inverse();
    let c_ne = q_ne.matrix();
    let c_nc = q_ne.compose(&state.car_attitude()).matrix();
    let mut map: [[f64; 21]; 21] =
        core::array::from_fn(|r| core::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
    for block in [0, 3, 6] {
        for r in 0..3 {
            for c in 0..3 {
                map[block + r][block + c] = f64::from(c_ne[(r, c)]);
            }
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            map[6 + r][15 + c] = -f64::from(c_nc[(r, c)]);
        }
    }
    for r in 0..21 {
        for c in 0..21 {
            let mut expected = 0.0;
            let mut magnitude = 0.0;
            for (i, row) in p.iter().enumerate() {
                for (k, value) in row.iter().enumerate() {
                    let term = map[r][i] * value * map[c][k];
                    expected += term;
                    magnitude += term.abs();
                }
            }
            let actual = f64::from(output.covariance[(r, c)]);
            assert!(
                (actual - expected).abs() <= 2e-6 * magnitude + 1e-15,
                "output covariance[{r},{c}]: {actual} versus {expected}"
            );
            assert_eq!(output.covariance[(r, c)], output.covariance[(c, r)]);
        }
        assert!(output.covariance[(r, r)] >= 0.0);
    }
}
