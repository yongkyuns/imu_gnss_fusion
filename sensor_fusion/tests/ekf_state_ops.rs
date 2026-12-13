use sensor_fusion::ekf::state_ops::{
    ERROR_STATE_DIM, ErrorState, NominalState, error_reset_jacobian,
};
use sensor_fusion::ekf::{IDX_B_F, IDX_B_W, IDX_POS_N, IDX_PSI_C, IDX_PSI_N, IDX_VEL_N};

fn quat_norm(q: [f32; 4]) -> f32 {
    q.iter().map(|v| v * v).sum::<f32>().sqrt()
}

#[test]
fn inject_zero_error_is_noop() {
    let mut x = NominalState {
        vn: 1.0,
        ve: 2.0,
        vd: 3.0,
        pn: 4.0,
        pe: 5.0,
        pd: 6.0,
        b_wx: 0.1,
        b_wy: 0.2,
        b_wz: 0.3,
        b_fx: 0.4,
        b_fy: 0.5,
        b_fz: 0.6,
        ..NominalState::default()
    };
    let before = x;
    x.inject_error(ErrorState::default());
    assert_eq!(x, before);
}

#[test]
fn inject_error_adds_true_minus_nominal_translational_and_correction_states() {
    let mut x = NominalState::default();
    x.inject_error(ErrorState {
        dv_n: [1.0, -2.0, 3.0],
        dp_n: [4.0, -5.0, 6.0],
        db_w: [0.01, -0.02, 0.03],
        db_f: [0.04, -0.05, 0.06],
        ..ErrorState::default()
    });
    assert_eq!([x.vn, x.ve, x.vd], [1.0, -2.0, 3.0]);
    assert_eq!([x.pn, x.pe, x.pd], [4.0, -5.0, 6.0]);
    assert_eq!([x.b_wx, x.b_wy, x.b_wz], [0.01, -0.02, 0.03]);
    assert_eq!([x.b_fx, x.b_fy, x.b_fz], [0.04, -0.05, 0.06]);
}

#[test]
fn inject_small_navigation_attitude_error_preserves_unit_norm() {
    let mut x = NominalState::default();
    x.inject_error(ErrorState {
        psi_n: [0.0, 0.0, 0.1],
        ..ErrorState::default()
    });
    assert!(x.q_ns3 > 0.0);
    assert!((quat_norm(x.sensor_attitude_quaternion()) - 1.0).abs() < 1.0e-6);
}

#[test]
fn opposite_small_angle_injections_nearly_cancel() {
    let mut x = NominalState::default();
    x.inject_error(ErrorState {
        psi_n: [0.01, -0.02, 0.03],
        ..ErrorState::default()
    });
    x.inject_error(ErrorState {
        psi_n: [-0.01, 0.02, -0.03],
        ..ErrorState::default()
    });
    for (a, b) in x
        .sensor_attitude_quaternion()
        .into_iter()
        .zip([1.0, 0.0, 0.0, 0.0])
    {
        assert!((a - b).abs() < 1.0e-4);
    }
}

#[test]
fn error_state_array_round_trip_matches_oan_order() {
    let dx = ErrorState {
        dp_n: [1.0, 2.0, 3.0],
        dv_n: [4.0, 5.0, 6.0],
        psi_n: [7.0, 8.0, 9.0],
        db_f: [10.0, 11.0, 12.0],
        db_w: [13.0, 14.0, 15.0],
        psi_c: [16.0, 17.0, 18.0],
    };
    let flat = dx.to_array();
    assert_eq!(flat.len(), ERROR_STATE_DIM);
    for (i, value) in flat.into_iter().enumerate() {
        assert_eq!(value, (i + 1) as f32);
    }
    for (offset, value) in [
        (IDX_POS_N, 1.0),
        (IDX_VEL_N, 4.0),
        (IDX_PSI_N, 7.0),
        (IDX_B_F, 10.0),
        (IDX_B_W, 13.0),
        (IDX_PSI_C, 16.0),
    ] {
        assert_eq!(flat[offset], value);
    }
    assert_eq!(ErrorState::from_array(flat), dx);
}

#[test]
fn left_mount_error_changes_mount_and_derived_car_attitude_only() {
    let mut x = NominalState::default();
    x.inject_error(ErrorState {
        psi_c: [0.0, 0.0, 0.1],
        ..ErrorState::default()
    });
    assert!(x.q_cs3 > 0.0);
    assert!((quat_norm(x.mount_quaternion()) - 1.0).abs() < 1.0e-6);
    assert_eq!(x.sensor_attitude_quaternion(), [1.0, 0.0, 0.0, 0.0]);
    assert!(x.car_attitude_quaternion()[3] < 0.0);
}

#[test]
fn reset_jacobian_is_identity_at_zero_error() {
    let g = error_reset_jacobian(ErrorState::default());
    for (r, row) in g.iter().enumerate() {
        for (c, value) in row.iter().enumerate() {
            assert!((*value - if r == c { 1.0 } else { 0.0 }).abs() < 1.0e-6);
        }
    }
}

#[test]
fn reset_jacobian_uses_positive_skew_for_both_left_errors() {
    let psi = [0.2, -0.4, 0.6];
    let g = error_reset_jacobian(ErrorState {
        psi_n: psi,
        psi_c: psi,
        ..ErrorState::default()
    });
    let expected = [[1.0, -0.3, -0.2], [0.3, 1.0, -0.1], [0.2, 0.1, 1.0]];
    for offset in [IDX_PSI_N, IDX_PSI_C] {
        for r in 0..3 {
            for c in 0..3 {
                assert!((g[offset + r][offset + c] - expected[r][c]).abs() < 1.0e-6);
            }
        }
    }
}
