{
// Sub Expressions
let tmp_hk_gps_pos_d_0: f32 = P[2][2] + R_POS_D;
let tmp_hk_gps_pos_d_1: f32 = 1.0_f32/tmp_hk_gps_pos_d_0;


// Observation Jacobians
H[2] = 1.0_f32;


// Kalman gains
K[0] = P[0][2]*tmp_hk_gps_pos_d_1;
K[1] = P[1][2]*tmp_hk_gps_pos_d_1;
K[2] = P[2][2]*tmp_hk_gps_pos_d_1;
K[3] = P[2][3]*tmp_hk_gps_pos_d_1;
K[4] = P[2][4]*tmp_hk_gps_pos_d_1;
K[5] = P[2][5]*tmp_hk_gps_pos_d_1;
K[6] = P[2][6]*tmp_hk_gps_pos_d_1;
K[7] = P[2][7]*tmp_hk_gps_pos_d_1;
K[8] = P[2][8]*tmp_hk_gps_pos_d_1;
K[9] = P[2][9]*tmp_hk_gps_pos_d_1;
K[10] = P[2][10]*tmp_hk_gps_pos_d_1;
K[11] = P[2][11]*tmp_hk_gps_pos_d_1;
K[12] = P[2][12]*tmp_hk_gps_pos_d_1;
K[13] = P[2][13]*tmp_hk_gps_pos_d_1;
K[14] = P[2][14]*tmp_hk_gps_pos_d_1;
K[15] = P[2][15]*tmp_hk_gps_pos_d_1;
K[16] = P[2][16]*tmp_hk_gps_pos_d_1;
K[17] = P[2][17]*tmp_hk_gps_pos_d_1;


// Innovation Variance
S = tmp_hk_gps_pos_d_0;
}
