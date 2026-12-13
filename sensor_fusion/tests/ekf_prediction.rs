use sensor_fusion::ekf::{ImuDelta, NominalState, generated::predict_nominal_with_gravity};

fn sideways_mount() -> NominalState {
    // C_bv = Rx(90 degrees): vehicle down maps to negative sensor Y.
    NominalState {
        q0: 1.0,
        q_bv0: core::f32::consts::FRAC_1_SQRT_2,
        q_bv1: core::f32::consts::FRAC_1_SQRT_2,
        ..NominalState::default()
    }
}

#[test]
fn production_prediction_keeps_rest_state_with_sideways_mount() {
    let mut nominal = sideways_mount();
    let dt = 0.01;
    let gravity = 9.81;
    predict_nominal_with_gravity(
        &mut nominal,
        ImuDelta {
            dvy: gravity * dt,
            dt,
            ..ImuDelta::default()
        },
        gravity,
    );

    assert!(nominal.vn.abs() < 1.0e-6);
    assert!(nominal.ve.abs() < 1.0e-6);
    assert!(nominal.vd.abs() < 1.0e-6);
}

#[test]
fn production_prediction_rotates_sensor_gyro_into_vehicle_axes() {
    let mut nominal = sideways_mount();
    predict_nominal_with_gravity(
        &mut nominal,
        ImuDelta {
            daz: 0.1,
            dt: 0.01,
            ..ImuDelta::default()
        },
        0.0,
    );

    // Sensor Z is vehicle Y for this mount.
    assert!((nominal.q0 - 1.0).abs() < 1.0e-6);
    assert!(nominal.q1.abs() < 1.0e-6);
    assert!((nominal.q2 - 0.05).abs() < 1.0e-6);
    assert!(nominal.q3.abs() < 1.0e-6);
}

#[test]
fn production_prediction_subtracts_sensor_gyro_bias() {
    let mut nominal = sideways_mount();
    nominal.bgx = 0.3;
    nominal.bgy = -0.2;
    nominal.bgz = 0.1;
    let dt = 0.01;
    let imu = ImuDelta {
        dax: nominal.bgx * dt,
        day: nominal.bgy * dt,
        daz: nominal.bgz * dt,
        dt,
        ..ImuDelta::default()
    };
    predict_nominal_with_gravity(&mut nominal, imu, 0.0);

    assert!((nominal.q0 - 1.0).abs() < 1.0e-6);
    assert!(nominal.q1.abs() < 1.0e-6);
    assert!(nominal.q2.abs() < 1.0e-6);
    assert!(nominal.q3.abs() < 1.0e-6);
}

#[test]
fn production_prediction_subtracts_sensor_accelerometer_bias() {
    let mut nominal = sideways_mount();
    nominal.bax = 0.5;
    nominal.bay = -0.4;
    nominal.baz = 0.3;
    let dt = 0.02;
    let imu = ImuDelta {
        dvx: nominal.bax * dt,
        dvy: nominal.bay * dt,
        dvz: nominal.baz * dt,
        dt,
        ..ImuDelta::default()
    };
    predict_nominal_with_gravity(&mut nominal, imu, 0.0);

    assert!(nominal.vn.abs() < 1.0e-6);
    assert!(nominal.ve.abs() < 1.0e-6);
    assert!(nominal.vd.abs() < 1.0e-6);
}
