use crate::ekf::state_ops::{ErrorState, NominalState};
use crate::ekf::{IDX_PSI_C, IDX_PSI_N, State};
use crate::math::{
    euler_to_quat_f32, mat_mul3_f32, mat_vec3_f32, quat_conj_f32, quat_multiply_f32,
    quat_to_dcm_f32, transpose3_f32,
};
use crate::{GnssSample, SensorFusion};

const EPS: f32 = 1.0e-5;

fn gnss_sample(t_s: f32) -> GnssSample {
    GnssSample {
        t_s,
        lat_deg: 42.0,
        lon_deg: -71.0,
        height_m: 12.0,
        vel_ned_mps: [6.0, 0.0, 0.0],
        pos_std_m: [1.0, 1.0, 1.5],
        vel_std_mps: [0.2, 0.2, 0.2],
        heading_rad: Some(0.0),
    }
}

#[test]
fn active_quaternion_rotation_matrix_is_c_ab() {
    let q_ab = euler_to_quat_f32(0.0, 0.0, core::f32::consts::FRAC_PI_2);
    let c_ab = quat_to_dcm_f32(q_ab);

    assert_vec_close(
        mat_vec3_f32(c_ab, [1.0, 0.0, 0.0]),
        [0.0, 1.0, 0.0],
        "C_ab x_b",
    );
    assert_vec_close(
        mat_vec3_f32(c_ab, [0.0, 1.0, 0.0]),
        [-1.0, 0.0, 0.0],
        "C_ab y_b",
    );

    let q_bc = euler_to_quat_f32(0.25, 0.0, 0.0);
    let c_bc = quat_to_dcm_f32(q_bc);
    let q_ac = quat_multiply_f32(q_ab, q_bc);
    assert_mat_close(
        quat_to_dcm_f32(q_ac),
        mat_mul3_f32(c_ab, c_bc),
        "R(q_ab q_bc)",
    );
}

#[test]
fn public_manual_mount_q_cs_maps_sensor_vectors_to_car_vectors() {
    let q_cs = euler_to_quat_f32(0.0, 0.0, core::f32::consts::FRAC_PI_2);
    let mut system = SensorFusion::with_mount(q_cs);
    assert_quat_close(system.mount_q_cs().unwrap(), q_cs, "public q_cs");
    assert_vec_close(
        mat_vec3_f32(quat_to_dcm_f32(q_cs), [1.0, 0.0, 0.0]),
        [0.0, 1.0, 0.0],
        "q_cs maps sensor X into car Y",
    );
    let update = system.process_gnss(gnss_sample(1.0));
    assert_quat_close(update.mount_q_cs.unwrap(), q_cs, "update q_cs");
    let state = system.ekf().unwrap();
    assert_quat_close(state.nominal.mount_quaternion(), q_cs, "stored q_cs");
    assert_quat_close(
        state.nominal.sensor_attitude_quaternion(),
        quat_multiply_f32(state.nominal.car_attitude_quaternion(), q_cs),
        "q_ns = q_nc q_cs",
    );
}

#[test]
fn inverse_mount_is_the_quaternion_conjugate() {
    let q_cs = euler_to_quat_f32(-0.35, 0.2, 0.6);
    let q_sc = quat_conj_f32(q_cs);
    let c_cs = quat_to_dcm_f32(q_cs);
    let c_sc = quat_to_dcm_f32(q_sc);
    assert_quat_close(
        quat_multiply_f32(q_cs, q_sc),
        [1.0, 0.0, 0.0, 0.0],
        "q_cs q_sc",
    );
    assert_mat_close(c_sc, transpose3_f32(c_cs), "C_sc");
    let x_s = [0.7, -0.2, 0.4];
    assert_vec_close(
        mat_vec3_f32(c_sc, mat_vec3_f32(c_cs, x_s)),
        x_s,
        "C_sc C_cs x_s",
    );
}

#[test]
fn runtime_uses_oan_left_navigation_and_car_errors_directly() {
    let q_en = local_ned_to_ecef_quaternion();
    let q_ns = euler_to_quat_f32(-0.18, 0.23, 1.07);
    let q_cs = euler_to_quat_f32(0.61, -0.47, 1.32);
    let nominal = NominalState {
        q_ns0: q_ns[0],
        q_ns1: q_ns[1],
        q_ns2: q_ns[2],
        q_ns3: q_ns[3],
        q_cs0: q_cs[0],
        q_cs1: q_cs[1],
        q_cs2: q_cs[2],
        q_cs3: q_cs[3],
        ..NominalState::default()
    };
    let psi_n = [0.0012, -0.0017, 0.0008];
    let psi_c = [-0.0014, 0.0006, 0.0011];
    for (psi_n, psi_c) in [(psi_n, [0.0; 3]), ([0.0; 3], psi_c), (psi_n, psi_c)] {
        let mut corrected = nominal;
        corrected.inject_error(ErrorState {
            psi_n,
            psi_c,
            ..ErrorState::default()
        });
        // OAN 0d33f229a0abbefeee084cc4306bdc3a47d5862f correctState uses
        // left corrections in e/c. Only navigation resolution changes n→e.
        let psi_e = mat_vec3_f32(quat_to_dcm_f32(q_en), psi_n);
        let q_es_oan = quat_multiply_f32(
            euler_to_quat_f32(psi_e[0], psi_e[1], psi_e[2]),
            quat_multiply_f32(q_en, q_ns),
        );
        let q_cs_oan = quat_multiply_f32(euler_to_quat_f32(psi_c[0], psi_c[1], psi_c[2]), q_cs);
        assert_quat_close(
            quat_multiply_f32(q_en, corrected.sensor_attitude_quaternion()),
            q_es_oan,
            "OAN sensor attitude left correction",
        );
        assert_quat_close(
            corrected.mount_quaternion(),
            q_cs_oan,
            "OAN car mount left correction",
        );
    }
}

#[test]
fn oan_ecef_and_local_ned_car_velocity_are_equivalent() {
    let q_en = local_ned_to_ecef_quaternion();
    let q_ns = euler_to_quat_f32(-0.18, 0.23, 1.07);
    let q_cs = euler_to_quat_f32(0.61, -0.47, 1.32);
    let q_es = quat_multiply_f32(q_en, q_ns);
    let v_n = [8.0, -1.5, 0.35];
    let v_e = mat_vec3_f32(quat_to_dcm_f32(q_en), v_n);
    let c_cs = quat_to_dcm_f32(q_cs);
    let v_c_ecef = mat_vec3_f32(
        mat_mul3_f32(c_cs, transpose3_f32(quat_to_dcm_f32(q_es))),
        v_e,
    );
    let v_c_ned = mat_vec3_f32(
        mat_mul3_f32(c_cs, transpose3_f32(quat_to_dcm_f32(q_ns))),
        v_n,
    );
    assert_vec_close(v_c_ned, v_c_ecef, "C_cs C_sn v_n = C_cs C_se v_e");
}

#[test]
fn derived_car_covariance_retains_sensor_mount_correlations() {
    let q_nc = euler_to_quat_f32(-0.24, 0.33, 1.17);
    let q_cs = euler_to_quat_f32(0.7, -0.8, 0.5);
    let q_ns = quat_multiply_f32(q_nc, q_cs);
    let c_nc = quat_to_dcm_f32(q_nc);
    let c_cn = transpose3_f32(c_nc);
    let car_cov = [
        [0.03, 0.002, -0.001],
        [0.002, 0.04, 0.003],
        [-0.001, 0.003, 0.08],
    ];
    let mount_cov = [[0.09, 0.01, 0.0], [0.01, 0.06, -0.02], [0.0, -0.02, 0.12]];
    let combined =
        core::array::from_fn(|i| core::array::from_fn(|j| car_cov[i][j] + mount_cov[i][j]));
    let sensor_cov = mat_mul3_f32(mat_mul3_f32(c_nc, combined), c_cn);
    let sensor_mount_cov = mat_mul3_f32(c_nc, mount_cov);
    let mut state = State {
        nominal: NominalState {
            q_ns0: q_ns[0],
            q_ns1: q_ns[1],
            q_ns2: q_ns[2],
            q_ns3: q_ns[3],
            q_cs0: q_cs[0],
            q_cs1: q_cs[1],
            q_cs2: q_cs[2],
            q_cs3: q_cs[3],
            ..NominalState::default()
        },
        ..State::default()
    };
    for i in 0..3 {
        for j in 0..3 {
            state.p[IDX_PSI_N + i][IDX_PSI_N + j] = sensor_cov[i][j];
            state.p[IDX_PSI_C + i][IDX_PSI_C + j] = mount_cov[i][j];
            state.p[IDX_PSI_N + i][IDX_PSI_C + j] = sensor_mount_cov[i][j];
            state.p[IDX_PSI_C + j][IDX_PSI_N + i] = sensor_mount_cov[i][j];
        }
    }
    assert_quat_close(
        state.nominal.car_attitude_quaternion(),
        q_nc,
        "derived q_nc",
    );
    assert_mat_close(
        state.car_attitude_covariance(),
        car_cov,
        "derived car covariance",
    );
}

fn local_ned_to_ecef_quaternion() -> [f32; 4] {
    // OAN lib/geo/lib_quatEcefToNed.m: q_ne = q_y(lat + pi/2) q_z(-lon).
    let lat = 42.0_f32.to_radians();
    let lon = -71.0_f32.to_radians();
    let q_ne = quat_multiply_f32(
        euler_to_quat_f32(0.0, lat + core::f32::consts::FRAC_PI_2, 0.0),
        euler_to_quat_f32(0.0, 0.0, -lon),
    );
    quat_conj_f32(q_ne)
}

fn assert_quat_close(actual: [f32; 4], expected: [f32; 4], label: &str) {
    for i in 0..4 {
        assert!(
            (actual[i] - expected[i]).abs() < EPS,
            "{label}[{i}] actual={} expected={}",
            actual[i],
            expected[i]
        );
    }
}

fn assert_vec_close(actual: [f32; 3], expected: [f32; 3], label: &str) {
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() < EPS,
            "{label}[{i}] actual={} expected={}",
            actual[i],
            expected[i]
        );
    }
}

fn assert_mat_close(actual: [[f32; 3]; 3], expected: [[f32; 3]; 3], label: &str) {
    for r in 0..3 {
        for c in 0..3 {
            assert!(
                (actual[r][c] - expected[r][c]).abs() < EPS,
                "{label}[{r}][{c}] actual={} expected={}",
                actual[r][c],
                expected[r][c]
            );
        }
    }
}
