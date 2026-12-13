{
// Sub Expressions
let tmp_hk_gps_pos_n_0: f32 = P[0][0] + R_POS_N;
let tmp_hk_gps_pos_n_1: f32 = 1.0_f32/tmp_hk_gps_pos_n_0;


// Observation Jacobians
H[0] = 1.0_f32;


// Kalman gains
K[0] = P[0][0]*tmp_hk_gps_pos_n_1;
K[1] = P[0][1]*tmp_hk_gps_pos_n_1;
K[2] = P[0][2]*tmp_hk_gps_pos_n_1;
K[3] = P[0][3]*tmp_hk_gps_pos_n_1;
K[4] = P[0][4]*tmp_hk_gps_pos_n_1;
K[5] = P[0][5]*tmp_hk_gps_pos_n_1;
K[6] = P[0][6]*tmp_hk_gps_pos_n_1;
K[7] = P[0][7]*tmp_hk_gps_pos_n_1;
K[8] = P[0][8]*tmp_hk_gps_pos_n_1;
K[9] = P[0][9]*tmp_hk_gps_pos_n_1;
K[10] = P[0][10]*tmp_hk_gps_pos_n_1;
K[11] = P[0][11]*tmp_hk_gps_pos_n_1;
K[12] = P[0][12]*tmp_hk_gps_pos_n_1;
K[13] = P[0][13]*tmp_hk_gps_pos_n_1;
K[14] = P[0][14]*tmp_hk_gps_pos_n_1;
K[15] = P[0][15]*tmp_hk_gps_pos_n_1;
K[16] = P[0][16]*tmp_hk_gps_pos_n_1;
K[17] = P[0][17]*tmp_hk_gps_pos_n_1;


// Innovation Variance
S = tmp_hk_gps_pos_n_0;
}
