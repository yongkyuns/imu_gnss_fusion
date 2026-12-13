{
// Sub Expressions
let tmp_hk_gps_pos_e_0: f32 = P[1][1] + R_POS_E;
let tmp_hk_gps_pos_e_1: f32 = 1.0_f32/tmp_hk_gps_pos_e_0;


// Observation Jacobians
H[1] = 1.0_f32;


// Kalman gains
K[0] = P[0][1]*tmp_hk_gps_pos_e_1;
K[1] = P[1][1]*tmp_hk_gps_pos_e_1;
K[2] = P[1][2]*tmp_hk_gps_pos_e_1;
K[3] = P[1][3]*tmp_hk_gps_pos_e_1;
K[4] = P[1][4]*tmp_hk_gps_pos_e_1;
K[5] = P[1][5]*tmp_hk_gps_pos_e_1;
K[6] = P[1][6]*tmp_hk_gps_pos_e_1;
K[7] = P[1][7]*tmp_hk_gps_pos_e_1;
K[8] = P[1][8]*tmp_hk_gps_pos_e_1;
K[9] = P[1][9]*tmp_hk_gps_pos_e_1;
K[10] = P[1][10]*tmp_hk_gps_pos_e_1;
K[11] = P[1][11]*tmp_hk_gps_pos_e_1;
K[12] = P[1][12]*tmp_hk_gps_pos_e_1;
K[13] = P[1][13]*tmp_hk_gps_pos_e_1;
K[14] = P[1][14]*tmp_hk_gps_pos_e_1;
K[15] = P[1][15]*tmp_hk_gps_pos_e_1;
K[16] = P[1][16]*tmp_hk_gps_pos_e_1;
K[17] = P[1][17]*tmp_hk_gps_pos_e_1;


// Innovation Variance
S = tmp_hk_gps_pos_e_0;
}
