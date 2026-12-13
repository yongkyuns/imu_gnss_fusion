use sensor_fusion::ekf::generated::{
    ERROR_STATES, NOISE_STATES, error_transition, predict_nominal, predict_nominal_with_gravity,
};
use sensor_fusion::ekf::state_ops::ErrorState;
use sensor_fusion::ekf::{
    IDX_B_F, IDX_B_W, IDX_POS_N, IDX_PSI_C, IDX_PSI_N, IDX_VEL_N, ImuDelta, NominalState,
};

fn sideways_sensor() -> NominalState {
    // q_cs=Rx(-90 degrees): sensor +Y specific force maps to car -Z.
    NominalState {
        q_ns0: core::f32::consts::FRAC_1_SQRT_2,
        q_ns1: -core::f32::consts::FRAC_1_SQRT_2,
        q_cs0: core::f32::consts::FRAC_1_SQRT_2,
        q_cs1: -core::f32::consts::FRAC_1_SQRT_2,
        ..NominalState::default()
    }
}

#[test]
fn production_prediction_keeps_rest_state_with_sideways_sensor() {
    let mut nominal = sideways_sensor();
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
    for v in [nominal.vn, nominal.ve, nominal.vd] {
        assert!(v.abs() < 1.0e-6);
    }
}

#[test]
fn prediction_propagates_sensor_attitude_and_derives_car_attitude() {
    let mut nominal = sideways_sensor();
    let mount = nominal.mount_quaternion();
    predict_nominal_with_gravity(
        &mut nominal,
        ImuDelta {
            daz: 0.1,
            dt: 0.01,
            ..ImuDelta::default()
        },
        0.0,
    );
    let q_nc = nominal.car_attitude_quaternion();
    // Sensor Z is car +Y; the stored sensor quaternion is not the car attitude.
    assert!(q_nc[1].abs() < 1.0e-6);
    assert!((q_nc[2] - 0.05 / (1.0025_f32).sqrt()).abs() < 1.0e-6);
    assert!(q_nc[3].abs() < 1.0e-6);
    assert_eq!(nominal.mount_quaternion(), mount);
}

#[test]
fn production_prediction_adds_sensor_gyro_correction() {
    let mut nominal = sideways_sensor();
    nominal.b_wx = 0.3;
    nominal.b_wy = -0.2;
    nominal.b_wz = 0.1;
    let before = nominal.sensor_attitude_quaternion();
    let dt = 0.01;
    let imu = ImuDelta {
        dax: -nominal.b_wx * dt,
        day: -nominal.b_wy * dt,
        daz: -nominal.b_wz * dt,
        dt,
        ..ImuDelta::default()
    };
    predict_nominal_with_gravity(&mut nominal, imu, 0.0);
    for (a, b) in nominal.sensor_attitude_quaternion().into_iter().zip(before) {
        assert!((a - b).abs() < 1.0e-6);
    }
}

#[test]
fn production_prediction_adds_sensor_specific_force_correction() {
    let mut nominal = sideways_sensor();
    nominal.b_fx = 0.5;
    nominal.b_fy = -0.4;
    nominal.b_fz = 0.3;
    let dt = 0.02;
    let imu = ImuDelta {
        dvx: -nominal.b_fx * dt,
        dvy: -nominal.b_fy * dt,
        dvz: -nominal.b_fz * dt,
        dt,
        ..ImuDelta::default()
    };
    predict_nominal_with_gravity(&mut nominal, imu, 0.0);
    for v in [nominal.vn, nominal.ve, nominal.vd] {
        assert!(v.abs() < 1.0e-6);
    }
}

#[test]
fn mount_does_not_enter_sensor_mechanization() {
    let mut a = sideways_sensor();
    let mut b = a;
    [b.q_cs0, b.q_cs1, b.q_cs2, b.q_cs3] = [1.0, 0.0, 0.0, 0.0];
    let imu = ImuDelta {
        dax: 0.01,
        day: -0.02,
        daz: 0.03,
        dvx: 0.1,
        dvy: -0.2,
        dvz: -0.3,
        dt: 0.02,
    };
    predict_nominal(&mut a, imu);
    predict_nominal(&mut b, imu);
    assert_eq!(
        a.sensor_attitude_quaternion(),
        b.sensor_attitude_quaternion()
    );
    assert_eq!([a.vn, a.ve, a.vd], [b.vn, b.ve, b.vd]);
}

fn fixture() -> NominalState {
    let mut x = NominalState {
        vn: 8.0,
        ve: -1.5,
        vd: 0.35,
        pn: 2.0,
        pe: -3.0,
        pd: 1.0,
        b_fx: 0.02,
        b_fy: -0.03,
        b_fz: 0.01,
        b_wx: 0.002,
        b_wy: -0.001,
        b_wz: 0.003,
        ..NominalState::default()
    };
    x.inject_error(ErrorState {
        psi_n: [0.4, -0.3, 0.7],
        psi_c: [-0.5, 0.2, 0.9],
        ..ErrorState::default()
    });
    x
}

fn difference(a: NominalState, b: NominalState) -> [f32; ERROR_STATES] {
    let mut out = [0.0; ERROR_STATES];
    let qa = mul(
        a.sensor_attitude_quaternion(),
        conj(b.sensor_attitude_quaternion()),
    );
    let qc = mul(a.mount_quaternion(), conj(b.mount_quaternion()));
    for (offset, block) in [
        (IDX_POS_N, [a.pn - b.pn, a.pe - b.pe, a.pd - b.pd]),
        (IDX_VEL_N, [a.vn - b.vn, a.ve - b.ve, a.vd - b.vd]),
        (IDX_PSI_N, [2.0 * qa[1], 2.0 * qa[2], 2.0 * qa[3]]),
        (IDX_B_F, [a.b_fx - b.b_fx, a.b_fy - b.b_fy, a.b_fz - b.b_fz]),
        (IDX_B_W, [a.b_wx - b.b_wx, a.b_wy - b.b_wy, a.b_wz - b.b_wz]),
        (IDX_PSI_C, [2.0 * qc[1], 2.0 * qc[2], 2.0 * qc[3]]),
    ] {
        out[offset..offset + 3].copy_from_slice(&block);
    }
    out
}

#[test]
fn generated_transition_matches_perturb_propagate_extract_for_every_error_state() {
    let x = fixture();
    let imu = ImuDelta {
        dax: 0.04,
        day: -0.02,
        daz: 0.03,
        dvx: 0.08,
        dvy: -0.03,
        dvz: -0.2,
        dt: 0.02,
    };
    let (f, _) = error_transition(&x, imu);
    let mut predicted = x;
    predict_nominal(&mut predicted, imu);
    const EPS: f32 = 0.001;
    for col in 0..ERROR_STATES {
        let mut dx = [0.0; ERROR_STATES];
        dx[col] = EPS;
        let mut plus = x;
        plus.inject_error(ErrorState::from_array(dx));
        predict_nominal(&mut plus, imu);
        dx[col] = -EPS;
        let mut minus = x;
        minus.inject_error(ErrorState::from_array(dx));
        predict_nominal(&mut minus, imu);
        let plus = difference(plus, predicted);
        let minus = difference(minus, predicted);
        for row in 0..ERROR_STATES {
            let numerical = (plus[row] - minus[row]) / (2.0 * EPS);
            assert!(
                (f[row][col] - numerical).abs() < 1.0e-3,
                "F[{row}][{col}]={} numerical={numerical}",
                f[row][col]
            );
        }
    }
}

#[test]
fn generated_noise_input_matches_sensor_increments_and_correction_random_walks() {
    let x = fixture();
    let imu = ImuDelta {
        dax: 0.04,
        day: -0.02,
        daz: 0.03,
        dvx: 0.08,
        dvy: -0.03,
        dvz: -0.2,
        dt: 0.02,
    };
    let (_, g) = error_transition(&x, imu);
    let mut predicted = x;
    predict_nominal(&mut predicted, imu);
    const EPS: f32 = 0.001;
    for col in 0..NOISE_STATES {
        let mut samples = [[0.0; ERROR_STATES]; 2];
        for (i, sign) in [1.0, -1.0].into_iter().enumerate() {
            let mut sample = imu;
            match col {
                0 => sample.dvx += sign * EPS,
                1 => sample.dvy += sign * EPS,
                2 => sample.dvz += sign * EPS,
                3 => sample.dax += sign * EPS,
                4 => sample.day += sign * EPS,
                5 => sample.daz += sign * EPS,
                _ => {}
            }
            let mut state = x;
            predict_nominal(&mut state, sample);
            let mut error = ErrorState::default();
            match col {
                6..=8 => error.db_f[col - 6] = sign * EPS * imu.dt,
                9..=11 => error.db_w[col - 9] = sign * EPS * imu.dt,
                12..=14 => error.psi_c[col - 12] = sign * EPS,
                _ => {}
            }
            state.inject_error(error);
            samples[i] = difference(state, predicted);
        }
        for row in 0..ERROR_STATES {
            let numerical = (samples[0][row] - samples[1][row]) / (2.0 * EPS);
            assert!(
                (g[row][col] - numerical).abs() < 1.0e-3,
                "G[{row}][{col}]={} numerical={numerical}",
                g[row][col]
            );
        }
    }
}

fn conj(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}
fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}
