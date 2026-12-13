{
// Generated first-order EKF attitude reset Jacobian block
let tmp_reset0: f32 = (1.0_f32/2.0_f32)*psi_nz;
let tmp_reset1: f32 = (1.0_f32/2.0_f32)*psi_ny;
let tmp_reset2: f32 = (1.0_f32/2.0_f32)*psi_nx;


G_reset_psi[0][0] = 1.0_f32;
G_reset_psi[1][0] = tmp_reset0;
G_reset_psi[2][0] = -tmp_reset1;
G_reset_psi[0][1] = -tmp_reset0;
G_reset_psi[1][1] = 1.0_f32;
G_reset_psi[2][1] = tmp_reset2;
G_reset_psi[0][2] = tmp_reset1;
G_reset_psi[1][2] = -tmp_reset2;
G_reset_psi[2][2] = 1.0_f32;


}
