use crate::ekf::state_ops::{ErrorState, NominalState};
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
fn public_manual_mount_q_bv_maps_vehicle_vectors_to_body_vectors() {
    let q_bv = euler_to_quat_f32(0.0, 0.0, core::f32::consts::FRAC_PI_2);
    let mut ekf_system = SensorFusion::with_mount(q_bv);

    assert_quat_close(ekf_system.mount_q_bv().unwrap(), q_bv, "public mount_q_bv");
    assert_vec_close(
        mat_vec3_f32(
            quat_to_dcm_f32(ekf_system.mount_q_bv().unwrap()),
            [1.0, 0.0, 0.0],
        ),
        [0.0, 1.0, 0.0],
        "public q_bv maps x_v into x_b",
    );

    let update = ekf_system.process_gnss(gnss_sample(1.0));
    assert_quat_close(update.mount_q_bv.unwrap(), q_bv, "update q_bv");
    let ekf = ekf_system.ekf().unwrap();
    assert_quat_close(
        [
            ekf.nominal.q_bv0,
            ekf.nominal.q_bv1,
            ekf.nominal.q_bv2,
            ekf.nominal.q_bv3,
        ],
        q_bv,
        "EKF q_bv stores q_bv",
    );
}

#[test]
fn inverse_mount_is_the_quaternion_conjugate() {
    let q_bv = quat_multiply_f32(
        euler_to_quat_f32(0.0, 0.0, 0.6),
        euler_to_quat_f32(-0.35, 0.0, 0.0),
    );
    let q_vb = quat_conj_f32(q_bv);
    let c_bv = quat_to_dcm_f32(q_bv);
    let c_vb = quat_to_dcm_f32(q_vb);

    assert_quat_close(
        quat_multiply_f32(q_bv, q_vb),
        [1.0, 0.0, 0.0, 0.0],
        "q_bv q_vb",
    );
    assert_mat_close(c_vb, transpose3_f32(c_bv), "C_vb");

    let x_v = [0.7, -0.2, 0.4];
    let x_b = mat_vec3_f32(c_bv, x_v);
    assert_vec_close(mat_vec3_f32(c_vb, x_b), x_v, "C_vb C_bv x_v");
}

#[test]
fn oan_left_errors_match_runtime_attitude_and_inverse_mount_corrections() {
    let q_en = local_ned_to_ecef_quaternion();
    let nominal = NominalState {
        q_nv: euler_to_quat_f32(-0.18, 0.23, 1.07),
        q_bv: euler_to_quat_f32(0.61, -0.47, 1.32),
        ..NominalState::identity()
    };
    let q_cs = quat_conj_f32(nominal.q_bv);
    let q_ev = quat_multiply_f32(q_en, nominal.q_nv);
    let q_es = quat_multiply_f32(q_ev, q_cs);
    let c_vb = quat_to_dcm_f32(q_cs);
    let c_ev = quat_to_dcm_f32(q_ev);

    // OAN 0d33f229a0abbefeee084cc4306bdc3a47d5862f,
    // demo/insGnssLoose/InsGnssFilterLoose.m: correctState left-multiplies
    // Euler-angle corrections into q_cs and q_es. The frame/error map in
    // docs/algorithms/frames.md is first order, so use milliradian errors.
    let dtheta_v = [0.0012, -0.0017, 0.0008];
    let dpsi_bv = [-0.0014, 0.0006, 0.0011];
    for (dtheta_v, dpsi_bv) in [
        (dtheta_v, [0.0; 3]),
        ([0.0; 3], dpsi_bv),
        (dtheta_v, dpsi_bv),
    ] {
        let mut corrected = nominal;
        corrected.inject_error(ErrorState {
            dtheta_v,
            dpsi_bv,
            ..ErrorState::zeros()
        });

        // The aligner's vehicle-local mount error is rho_v = C_vb dpsi_bv;
        // inversion changes its sign in OAN's car-local left error.
        let rho_v = mat_vec3_f32(c_vb, dpsi_bv);
        let psi_cc = rho_v.map(|component| -component);
        let psi_ee = mat_vec3_f32(c_ev, core::array::from_fn(|i| dtheta_v[i] - rho_v[i]));
        let q_cs_oan = quat_multiply_f32(euler_to_quat_f32(psi_cc[0], psi_cc[1], psi_cc[2]), q_cs);
        let q_es_oan = quat_multiply_f32(euler_to_quat_f32(psi_ee[0], psi_ee[1], psi_ee[2]), q_es);

        assert_quat_close(
            quat_conj_f32(corrected.q_bv),
            q_cs_oan,
            "OAN inverse mount left correction",
        );
        assert_quat_close(
            quat_multiply_f32(
                quat_multiply_f32(q_en, corrected.q_nv),
                quat_conj_f32(corrected.q_bv),
            ),
            q_es_oan,
            "OAN sensor attitude left correction",
        );
    }
}

#[test]
fn oan_ecef_nhc_and_local_vehicle_velocity_are_equivalent() {
    let q_en = local_ned_to_ecef_quaternion();
    let q_nv = euler_to_quat_f32(-0.18, 0.23, 1.07);
    let q_bv = euler_to_quat_f32(0.61, -0.47, 1.32);
    let q_cs = quat_conj_f32(q_bv);
    let q_es = quat_multiply_f32(quat_multiply_f32(q_en, q_nv), q_cs);
    let v_n = [8.0, -1.5, 0.35];
    let v_e = mat_vec3_f32(quat_to_dcm_f32(q_en), v_n);

    // The pinned OAN InsGnssFilterLoose.prepNhcUpdate predicts
    // v_c = C_cs C_es^T v_e and constrains its lateral/vertical components.
    let v_c = mat_vec3_f32(
        mat_mul3_f32(quat_to_dcm_f32(q_cs), transpose3_f32(quat_to_dcm_f32(q_es))),
        v_e,
    );
    let v_v = mat_vec3_f32(transpose3_f32(quat_to_dcm_f32(q_nv)), v_n);
    assert_vec_close(v_c, v_v, "OAN C_cs C_se v_e = C_vn v_n");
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
