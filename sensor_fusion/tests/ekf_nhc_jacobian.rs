use sensor_fusion::ekf::state_ops::ErrorState;
use sensor_fusion::ekf::{IDX_PSI_C, NominalState};
use sensor_fusion::generated_ekf::{self, ERROR_STATES};

#[test]
fn car_velocity_jacobians_match_full_sensor_attitude_and_mount_model() {
    let mut nominal = NominalState {
        vn: 8.0,
        ve: -1.5,
        vd: 0.35,
        ..NominalState::default()
    };
    nominal.inject_error(ErrorState {
        psi_n: [0.2, -0.3, 0.7],
        psi_c: [-0.5, 0.4, 0.8],
        ..ErrorState::default()
    });
    let p = [[0.0; ERROR_STATES]; ERROR_STATES];
    let observations = [
        generated_ekf::car_vel_x_observation(&nominal, &p, 1.0),
        generated_ekf::car_vel_y_observation(&nominal, &p, 1.0),
        generated_ekf::car_vel_z_observation(&nominal, &p, 1.0),
    ];
    for (component, obs) in observations.into_iter().enumerate() {
        for (state, jacobian) in obs.h.iter().enumerate() {
            let numerical = finite_difference(&nominal, state, component);
            assert!(
                (*jacobian - numerical).abs() < 2.0e-3,
                "car component{component} H[{state}]={} numerical={numerical}",
                jacobian
            );
        }
    }
    // Mounting is an explicit NHC observation dependency in the OAN state.
    assert!(observations[1].h[IDX_PSI_C..].iter().any(|x| x.abs() > 1.0));
    assert!(observations[2].h[IDX_PSI_C..].iter().any(|x| x.abs() > 1.0));
}

fn finite_difference(nominal: &NominalState, state: usize, component: usize) -> f32 {
    let eps = 1.0e-3;
    let mut dx = [0.0; ERROR_STATES];
    dx[state] = eps;
    let mut plus = *nominal;
    plus.inject_error(ErrorState::from_array(dx));
    dx[state] = -eps;
    let mut minus = *nominal;
    minus.inject_error(ErrorState::from_array(dx));
    (car_velocity(&plus)[component] - car_velocity(&minus)[component]) / (2.0 * eps)
}

fn car_velocity(n: &NominalState) -> [f32; 3] {
    let q_ns = n.sensor_attitude_quaternion();
    let q_sn = [q_ns[0], -q_ns[1], -q_ns[2], -q_ns[3]];
    // Independently compose C_cs C_sn v_n, rather than differentiating the
    // generated row or assuming the stored sensor attitude is car attitude.
    rotate(n.mount_quaternion(), rotate(q_sn, [n.vn, n.ve, n.vd]))
}

fn rotate([w, x, y, z]: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    [
        (1.0 - 2.0 * y * y - 2.0 * z * z) * v[0]
            + 2.0 * (x * y - w * z) * v[1]
            + 2.0 * (x * z + w * y) * v[2],
        2.0 * (x * y + w * z) * v[0]
            + (1.0 - 2.0 * x * x - 2.0 * z * z) * v[1]
            + 2.0 * (y * z - w * x) * v[2],
        2.0 * (x * z - w * y) * v[0]
            + 2.0 * (y * z + w * x) * v[1]
            + (1.0 - 2.0 * x * x - 2.0 * y * y) * v[2],
    ]
}
