use sensor_fusion::ekf::state_ops::{
    ERROR_STATE_DIM, ErrorState, IDX_DBA_X, IDX_DBG_X, IDX_DPOS_N, IDX_DPSI_BV_X, IDX_DTHETA_Z,
    IDX_DVEL_N, NominalState, error_reset_jacobian,
};

fn quat_norm(q: [f32; 4]) -> f32 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

#[test]
fn inject_zero_error_is_noop() {
    let mut x = NominalState::identity();
    x.vel_n = [1.0, 2.0, 3.0];
    x.pos_n = [4.0, 5.0, 6.0];
    x.gyro_bias_b = [0.1, 0.2, 0.3];
    x.accel_bias_b = [0.4, 0.5, 0.6];
    let before = x;

    x.inject_error(ErrorState::default());

    assert_eq!(x, before);
}

#[test]
fn inject_error_updates_nominal_translational_and_bias_states() {
    let mut x = NominalState::identity();
    x.inject_error(ErrorState {
        dtheta_v: [0.0, 0.0, 0.0],
        dvel_n: [1.0, -2.0, 3.0],
        dpos_n: [4.0, -5.0, 6.0],
        dgyro_bias_b: [0.01, -0.02, 0.03],
        daccel_bias_b: [0.04, -0.05, 0.06],
        dpsi_bv: [0.0, 0.0, 0.0],
    });

    assert_eq!(x.vel_n, [1.0, -2.0, 3.0]);
    assert_eq!(x.pos_n, [4.0, -5.0, 6.0]);
    assert_eq!(x.gyro_bias_b, [0.01, -0.02, 0.03]);
    assert_eq!(x.accel_bias_b, [0.04, -0.05, 0.06]);
}

#[test]
fn inject_small_attitude_error_rotates_quaternion_and_keeps_unit_norm() {
    let mut x = NominalState::identity();
    x.inject_error(ErrorState {
        dtheta_v: [0.0, 0.0, 0.1],
        ..ErrorState::default()
    });

    assert!(x.q_nv[3] > 0.0);
    assert!((quat_norm(x.q_nv) - 1.0).abs() < 1.0e-6);
}

#[test]
fn opposite_small_angle_injections_nearly_cancel() {
    let mut x = NominalState::identity();
    x.inject_error(ErrorState {
        dtheta_v: [0.01, -0.02, 0.03],
        ..ErrorState::default()
    });
    x.inject_error(ErrorState {
        dtheta_v: [-0.01, 0.02, -0.03],
        ..ErrorState::default()
    });

    assert!((x.q_nv[0] - 1.0).abs() < 1.0e-4);
    assert!(x.q_nv[1].abs() < 1.0e-4);
    assert!(x.q_nv[2].abs() < 1.0e-4);
    assert!(x.q_nv[3].abs() < 1.0e-4);
}

#[test]
fn error_state_array_round_trip_preserves_layout() {
    let dx = ErrorState {
        dtheta_v: [1.0, 2.0, 3.0],
        dvel_n: [4.0, 5.0, 6.0],
        dpos_n: [7.0, 8.0, 9.0],
        dgyro_bias_b: [10.0, 11.0, 12.0],
        daccel_bias_b: [13.0, 14.0, 15.0],
        dpsi_bv: [16.0, 17.0, 18.0],
    };
    let flat = dx.to_array();
    assert_eq!(flat.len(), ERROR_STATE_DIM);
    assert_eq!(flat[IDX_DTHETA_Z], 3.0);
    assert_eq!(flat[IDX_DVEL_N], 4.0);
    assert_eq!(flat[IDX_DPOS_N], 7.0);
    assert_eq!(flat[IDX_DBG_X], 10.0);
    assert_eq!(flat[IDX_DBA_X], 13.0);
    assert_eq!(flat[IDX_DPSI_BV_X], 16.0);
    assert_eq!(ErrorState::from_array(flat), dx);
}

#[test]
fn inject_small_mount_error_rotates_mount_quaternion() {
    let mut x = NominalState::identity();
    x.inject_error(ErrorState {
        dpsi_bv: [0.0, 0.0, 0.1],
        ..ErrorState::default()
    });

    assert!(x.q_bv[3] > 0.0);
    assert!((quat_norm(x.q_bv) - 1.0).abs() < 1.0e-6);
    assert_eq!(x.q_nv, [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn reset_jacobian_is_identity_at_zero_error() {
    let g = error_reset_jacobian(ErrorState::default());
    for (r, row) in g.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((*value - expected).abs() < 1.0e-6);
        }
    }
}

#[test]
fn reset_jacobian_attitude_and_mount_have_opposite_injection_signs() {
    let dtheta = [0.2, -0.4, 0.6];
    let g = error_reset_jacobian(ErrorState {
        dtheta_v: dtheta,
        dpsi_bv: dtheta,
        ..ErrorState::default()
    });

    let expected = [[1.0, 0.3, 0.2], [-0.3, 1.0, 0.1], [-0.2, -0.1, 1.0]];

    for r in 0..3 {
        for c in 0..3 {
            assert!((g[r][c] - expected[r][c]).abs() < 1.0e-6);
            assert!((g[IDX_DPSI_BV_X + r][IDX_DPSI_BV_X + c] - expected[c][r]).abs() < 1.0e-6);
        }
    }
}
