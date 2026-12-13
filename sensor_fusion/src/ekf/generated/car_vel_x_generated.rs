{
// Sub Expressions
let tmp_hk_car_vel_x_0: f32 = q_cs0*q_cs2;
let tmp_hk_car_vel_x_1: f32 = q_cs1*q_cs3;
let tmp_hk_car_vel_x_2: f32 = tmp_hk_car_vel_x_0 + tmp_hk_car_vel_x_1;
let tmp_hk_car_vel_x_3: f32 = q_ns0*q_ns2;
let tmp_hk_car_vel_x_4: f32 = q_ns1*q_ns3;
let tmp_hk_car_vel_x_5: f32 = tmp_hk_car_vel_x_3 + tmp_hk_car_vel_x_4;
let tmp_hk_car_vel_x_6: f32 = q_cs0*q_cs3;
let tmp_hk_car_vel_x_7: f32 = q_cs1*q_cs2;
let tmp_hk_car_vel_x_8: f32 = tmp_hk_car_vel_x_6 - tmp_hk_car_vel_x_7;
let tmp_hk_car_vel_x_9: f32 = q_ns0*q_ns3;
let tmp_hk_car_vel_x_10: f32 = q_ns1*q_ns2;
let tmp_hk_car_vel_x_11: f32 = -tmp_hk_car_vel_x_10 + tmp_hk_car_vel_x_9;
let tmp_hk_car_vel_x_12: f32 = 2.0_f32*q_cs3*q_cs3;
let tmp_hk_car_vel_x_13: f32 = 2.0_f32*q_cs2*q_cs2 - 1.0_f32;
let tmp_hk_car_vel_x_14: f32 = tmp_hk_car_vel_x_12 + tmp_hk_car_vel_x_13;
let tmp_hk_car_vel_x_15: f32 = 2.0_f32*q_ns2*q_ns2;
let tmp_hk_car_vel_x_16: f32 = 2.0_f32*q_ns3*q_ns3 - 1.0_f32;
let tmp_hk_car_vel_x_17: f32 = tmp_hk_car_vel_x_15 + tmp_hk_car_vel_x_16;
let tmp_hk_car_vel_x_18: f32 = 4.0_f32*tmp_hk_car_vel_x_11*tmp_hk_car_vel_x_8 + tmp_hk_car_vel_x_14*tmp_hk_car_vel_x_17 + 4.0_f32*tmp_hk_car_vel_x_2*tmp_hk_car_vel_x_5;
let tmp_hk_car_vel_x_19: f32 = q_ns0*q_ns1;
let tmp_hk_car_vel_x_20: f32 = q_ns2*q_ns3;
let tmp_hk_car_vel_x_21: f32 = tmp_hk_car_vel_x_19 - tmp_hk_car_vel_x_20;
let tmp_hk_car_vel_x_22: f32 = tmp_hk_car_vel_x_10 + tmp_hk_car_vel_x_9;
let tmp_hk_car_vel_x_23: f32 = 2.0_f32*q_ns1*q_ns1;
let tmp_hk_car_vel_x_24: f32 = tmp_hk_car_vel_x_16 + tmp_hk_car_vel_x_23;
let tmp_hk_car_vel_x_25: f32 = tmp_hk_car_vel_x_14*tmp_hk_car_vel_x_22 + 2.0_f32*tmp_hk_car_vel_x_2*tmp_hk_car_vel_x_21 - tmp_hk_car_vel_x_24*tmp_hk_car_vel_x_8;
let tmp_hk_car_vel_x_26: f32 = tmp_hk_car_vel_x_19 + tmp_hk_car_vel_x_20;
let tmp_hk_car_vel_x_27: f32 = tmp_hk_car_vel_x_15 + tmp_hk_car_vel_x_23 - 1.0_f32;
let tmp_hk_car_vel_x_28: f32 = tmp_hk_car_vel_x_3 - tmp_hk_car_vel_x_4;
let tmp_hk_car_vel_x_29: f32 = -tmp_hk_car_vel_x_14*tmp_hk_car_vel_x_28 + tmp_hk_car_vel_x_2*tmp_hk_car_vel_x_27 + 2.0_f32*tmp_hk_car_vel_x_26*tmp_hk_car_vel_x_8;
let tmp_hk_car_vel_x_30: f32 = -tmp_hk_car_vel_x_25*vd + tmp_hk_car_vel_x_29*ve;
let tmp_hk_car_vel_x_31: f32 = 2.0_f32*vn;
let tmp_hk_car_vel_x_32: f32 = tmp_hk_car_vel_x_18*vd + tmp_hk_car_vel_x_29*tmp_hk_car_vel_x_31;
let tmp_hk_car_vel_x_33: f32 = tmp_hk_car_vel_x_18*ve + tmp_hk_car_vel_x_25*tmp_hk_car_vel_x_31;
let tmp_hk_car_vel_x_34: f32 = q_cs0*q_cs1;
let tmp_hk_car_vel_x_35: f32 = q_cs2*q_cs3;
let tmp_hk_car_vel_x_36: f32 = tmp_hk_car_vel_x_34 + tmp_hk_car_vel_x_35;
let tmp_hk_car_vel_x_37: f32 = tmp_hk_car_vel_x_0 - tmp_hk_car_vel_x_1;
let tmp_hk_car_vel_x_38: f32 = 2.0_f32*q_cs1*q_cs1;
let tmp_hk_car_vel_x_39: f32 = tmp_hk_car_vel_x_13 + tmp_hk_car_vel_x_38;
let tmp_hk_car_vel_x_40: f32 = -tmp_hk_car_vel_x_31*(2.0_f32*tmp_hk_car_vel_x_11*tmp_hk_car_vel_x_36 - tmp_hk_car_vel_x_17*tmp_hk_car_vel_x_37 + tmp_hk_car_vel_x_39*tmp_hk_car_vel_x_5) + vd*(4.0_f32*tmp_hk_car_vel_x_26*tmp_hk_car_vel_x_36 + tmp_hk_car_vel_x_27*tmp_hk_car_vel_x_39 + 4.0_f32*tmp_hk_car_vel_x_28*tmp_hk_car_vel_x_37) - 2.0_f32*ve*(-tmp_hk_car_vel_x_21*tmp_hk_car_vel_x_39 + 2.0_f32*tmp_hk_car_vel_x_22*tmp_hk_car_vel_x_37 + tmp_hk_car_vel_x_24*tmp_hk_car_vel_x_36);
let tmp_hk_car_vel_x_41: f32 = tmp_hk_car_vel_x_6 + tmp_hk_car_vel_x_7;
let tmp_hk_car_vel_x_42: f32 = tmp_hk_car_vel_x_12 + tmp_hk_car_vel_x_38 - 1.0_f32;
let tmp_hk_car_vel_x_43: f32 = tmp_hk_car_vel_x_34 - tmp_hk_car_vel_x_35;
let tmp_hk_car_vel_x_44: f32 = tmp_hk_car_vel_x_31*(-tmp_hk_car_vel_x_11*tmp_hk_car_vel_x_42 + tmp_hk_car_vel_x_17*tmp_hk_car_vel_x_41 + 2.0_f32*tmp_hk_car_vel_x_43*tmp_hk_car_vel_x_5) + 2.0_f32*vd*(tmp_hk_car_vel_x_26*tmp_hk_car_vel_x_42 - tmp_hk_car_vel_x_27*tmp_hk_car_vel_x_43 + 2.0_f32*tmp_hk_car_vel_x_28*tmp_hk_car_vel_x_41) - ve*(4.0_f32*tmp_hk_car_vel_x_21*tmp_hk_car_vel_x_43 + 4.0_f32*tmp_hk_car_vel_x_22*tmp_hk_car_vel_x_41 + tmp_hk_car_vel_x_24*tmp_hk_car_vel_x_42);
let tmp_hk_car_vel_x_45: f32 = 2.0_f32*tmp_hk_car_vel_x_25;
let tmp_hk_car_vel_x_46: f32 = 2.0_f32*tmp_hk_car_vel_x_29;
let tmp_hk_car_vel_x_47: f32 = 2.0_f32*tmp_hk_car_vel_x_30;
let tmp_hk_car_vel_x_48: f32 = P[3][16]*tmp_hk_car_vel_x_40 + P[3][17]*tmp_hk_car_vel_x_44 + P[3][3]*tmp_hk_car_vel_x_18 - P[3][4]*tmp_hk_car_vel_x_45 - P[3][5]*tmp_hk_car_vel_x_46 + P[3][6]*tmp_hk_car_vel_x_47 - P[3][7]*tmp_hk_car_vel_x_32 + P[3][8]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_49: f32 = P[3][4]*tmp_hk_car_vel_x_18 + P[4][16]*tmp_hk_car_vel_x_40 + P[4][17]*tmp_hk_car_vel_x_44 - P[4][4]*tmp_hk_car_vel_x_45 - P[4][5]*tmp_hk_car_vel_x_46 + P[4][6]*tmp_hk_car_vel_x_47 - P[4][7]*tmp_hk_car_vel_x_32 + P[4][8]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_50: f32 = P[3][5]*tmp_hk_car_vel_x_18 - P[4][5]*tmp_hk_car_vel_x_45 + P[5][16]*tmp_hk_car_vel_x_40 + P[5][17]*tmp_hk_car_vel_x_44 - P[5][5]*tmp_hk_car_vel_x_46 + P[5][6]*tmp_hk_car_vel_x_47 - P[5][7]*tmp_hk_car_vel_x_32 + P[5][8]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_51: f32 = P[3][8]*tmp_hk_car_vel_x_18 - P[4][8]*tmp_hk_car_vel_x_45 - P[5][8]*tmp_hk_car_vel_x_46 + P[6][8]*tmp_hk_car_vel_x_47 - P[7][8]*tmp_hk_car_vel_x_32 + P[8][16]*tmp_hk_car_vel_x_40 + P[8][17]*tmp_hk_car_vel_x_44 + P[8][8]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_52: f32 = P[3][6]*tmp_hk_car_vel_x_18 - P[4][6]*tmp_hk_car_vel_x_45 - P[5][6]*tmp_hk_car_vel_x_46 + P[6][16]*tmp_hk_car_vel_x_40 + P[6][17]*tmp_hk_car_vel_x_44 + P[6][6]*tmp_hk_car_vel_x_47 - P[6][7]*tmp_hk_car_vel_x_32 + P[6][8]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_53: f32 = P[3][7]*tmp_hk_car_vel_x_18 - P[4][7]*tmp_hk_car_vel_x_45 - P[5][7]*tmp_hk_car_vel_x_46 + P[6][7]*tmp_hk_car_vel_x_47 + P[7][16]*tmp_hk_car_vel_x_40 + P[7][17]*tmp_hk_car_vel_x_44 - P[7][7]*tmp_hk_car_vel_x_32 + P[7][8]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_54: f32 = P[16][16]*tmp_hk_car_vel_x_40 + P[16][17]*tmp_hk_car_vel_x_44 + P[3][16]*tmp_hk_car_vel_x_18 - P[4][16]*tmp_hk_car_vel_x_45 - P[5][16]*tmp_hk_car_vel_x_46 + P[6][16]*tmp_hk_car_vel_x_47 - P[7][16]*tmp_hk_car_vel_x_32 + P[8][16]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_55: f32 = P[16][17]*tmp_hk_car_vel_x_40 + P[17][17]*tmp_hk_car_vel_x_44 + P[3][17]*tmp_hk_car_vel_x_18 - P[4][17]*tmp_hk_car_vel_x_45 - P[5][17]*tmp_hk_car_vel_x_46 + P[6][17]*tmp_hk_car_vel_x_47 - P[7][17]*tmp_hk_car_vel_x_32 + P[8][17]*tmp_hk_car_vel_x_33;
let tmp_hk_car_vel_x_56: f32 = R_CAR_VEL + tmp_hk_car_vel_x_18*tmp_hk_car_vel_x_48 - tmp_hk_car_vel_x_32*tmp_hk_car_vel_x_53 + tmp_hk_car_vel_x_33*tmp_hk_car_vel_x_51 + tmp_hk_car_vel_x_40*tmp_hk_car_vel_x_54 + tmp_hk_car_vel_x_44*tmp_hk_car_vel_x_55 - tmp_hk_car_vel_x_45*tmp_hk_car_vel_x_49 - tmp_hk_car_vel_x_46*tmp_hk_car_vel_x_50 + tmp_hk_car_vel_x_47*tmp_hk_car_vel_x_52;
let tmp_hk_car_vel_x_57: f32 = 1.0_f32/tmp_hk_car_vel_x_56;


// Observation Jacobians
H[3] = tmp_hk_car_vel_x_18;
H[4] = -2.0_f32*tmp_hk_car_vel_x_25;
H[5] = -2.0_f32*tmp_hk_car_vel_x_29;
H[6] = 2.0_f32*tmp_hk_car_vel_x_30;
H[7] = -tmp_hk_car_vel_x_32;
H[8] = tmp_hk_car_vel_x_33;
H[16] = tmp_hk_car_vel_x_40;
H[17] = tmp_hk_car_vel_x_44;


// Kalman gains
K[0] = tmp_hk_car_vel_x_57*(P[0][16]*tmp_hk_car_vel_x_40 + P[0][17]*tmp_hk_car_vel_x_44 + P[0][3]*tmp_hk_car_vel_x_18 - P[0][4]*tmp_hk_car_vel_x_45 - P[0][5]*tmp_hk_car_vel_x_46 + P[0][6]*tmp_hk_car_vel_x_47 - P[0][7]*tmp_hk_car_vel_x_32 + P[0][8]*tmp_hk_car_vel_x_33);
K[1] = tmp_hk_car_vel_x_57*(P[1][16]*tmp_hk_car_vel_x_40 + P[1][17]*tmp_hk_car_vel_x_44 + P[1][3]*tmp_hk_car_vel_x_18 - P[1][4]*tmp_hk_car_vel_x_45 - P[1][5]*tmp_hk_car_vel_x_46 + P[1][6]*tmp_hk_car_vel_x_47 - P[1][7]*tmp_hk_car_vel_x_32 + P[1][8]*tmp_hk_car_vel_x_33);
K[2] = tmp_hk_car_vel_x_57*(P[2][16]*tmp_hk_car_vel_x_40 + P[2][17]*tmp_hk_car_vel_x_44 + P[2][3]*tmp_hk_car_vel_x_18 - P[2][4]*tmp_hk_car_vel_x_45 - P[2][5]*tmp_hk_car_vel_x_46 + P[2][6]*tmp_hk_car_vel_x_47 - P[2][7]*tmp_hk_car_vel_x_32 + P[2][8]*tmp_hk_car_vel_x_33);
K[3] = tmp_hk_car_vel_x_48*tmp_hk_car_vel_x_57;
K[4] = tmp_hk_car_vel_x_49*tmp_hk_car_vel_x_57;
K[5] = tmp_hk_car_vel_x_50*tmp_hk_car_vel_x_57;
K[6] = tmp_hk_car_vel_x_52*tmp_hk_car_vel_x_57;
K[7] = tmp_hk_car_vel_x_53*tmp_hk_car_vel_x_57;
K[8] = tmp_hk_car_vel_x_51*tmp_hk_car_vel_x_57;
K[9] = tmp_hk_car_vel_x_57*(P[3][9]*tmp_hk_car_vel_x_18 - P[4][9]*tmp_hk_car_vel_x_45 - P[5][9]*tmp_hk_car_vel_x_46 + P[6][9]*tmp_hk_car_vel_x_47 - P[7][9]*tmp_hk_car_vel_x_32 + P[8][9]*tmp_hk_car_vel_x_33 + P[9][16]*tmp_hk_car_vel_x_40 + P[9][17]*tmp_hk_car_vel_x_44);
K[10] = tmp_hk_car_vel_x_57*(P[10][16]*tmp_hk_car_vel_x_40 + P[10][17]*tmp_hk_car_vel_x_44 + P[3][10]*tmp_hk_car_vel_x_18 - P[4][10]*tmp_hk_car_vel_x_45 - P[5][10]*tmp_hk_car_vel_x_46 + P[6][10]*tmp_hk_car_vel_x_47 - P[7][10]*tmp_hk_car_vel_x_32 + P[8][10]*tmp_hk_car_vel_x_33);
K[11] = tmp_hk_car_vel_x_57*(P[11][16]*tmp_hk_car_vel_x_40 + P[11][17]*tmp_hk_car_vel_x_44 + P[3][11]*tmp_hk_car_vel_x_18 - P[4][11]*tmp_hk_car_vel_x_45 - P[5][11]*tmp_hk_car_vel_x_46 + P[6][11]*tmp_hk_car_vel_x_47 - P[7][11]*tmp_hk_car_vel_x_32 + P[8][11]*tmp_hk_car_vel_x_33);
K[12] = tmp_hk_car_vel_x_57*(P[12][16]*tmp_hk_car_vel_x_40 + P[12][17]*tmp_hk_car_vel_x_44 + P[3][12]*tmp_hk_car_vel_x_18 - P[4][12]*tmp_hk_car_vel_x_45 - P[5][12]*tmp_hk_car_vel_x_46 + P[6][12]*tmp_hk_car_vel_x_47 - P[7][12]*tmp_hk_car_vel_x_32 + P[8][12]*tmp_hk_car_vel_x_33);
K[13] = tmp_hk_car_vel_x_57*(P[13][16]*tmp_hk_car_vel_x_40 + P[13][17]*tmp_hk_car_vel_x_44 + P[3][13]*tmp_hk_car_vel_x_18 - P[4][13]*tmp_hk_car_vel_x_45 - P[5][13]*tmp_hk_car_vel_x_46 + P[6][13]*tmp_hk_car_vel_x_47 - P[7][13]*tmp_hk_car_vel_x_32 + P[8][13]*tmp_hk_car_vel_x_33);
K[14] = tmp_hk_car_vel_x_57*(P[14][16]*tmp_hk_car_vel_x_40 + P[14][17]*tmp_hk_car_vel_x_44 + P[3][14]*tmp_hk_car_vel_x_18 - P[4][14]*tmp_hk_car_vel_x_45 - P[5][14]*tmp_hk_car_vel_x_46 + P[6][14]*tmp_hk_car_vel_x_47 - P[7][14]*tmp_hk_car_vel_x_32 + P[8][14]*tmp_hk_car_vel_x_33);
K[15] = tmp_hk_car_vel_x_57*(P[15][16]*tmp_hk_car_vel_x_40 + P[15][17]*tmp_hk_car_vel_x_44 + P[3][15]*tmp_hk_car_vel_x_18 - P[4][15]*tmp_hk_car_vel_x_45 - P[5][15]*tmp_hk_car_vel_x_46 + P[6][15]*tmp_hk_car_vel_x_47 - P[7][15]*tmp_hk_car_vel_x_32 + P[8][15]*tmp_hk_car_vel_x_33);
K[16] = tmp_hk_car_vel_x_54*tmp_hk_car_vel_x_57;
K[17] = tmp_hk_car_vel_x_55*tmp_hk_car_vel_x_57;


// Innovation Variance
S = tmp_hk_car_vel_x_56;
}
