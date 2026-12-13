{
// Sub Expressions
let tmp_hk_car_vel_y_0: f32 = q_ns0*q_ns2;
let tmp_hk_car_vel_y_1: f32 = q_ns1*q_ns3;
let tmp_hk_car_vel_y_2: f32 = tmp_hk_car_vel_y_0 + tmp_hk_car_vel_y_1;
let tmp_hk_car_vel_y_3: f32 = q_cs0*q_cs1;
let tmp_hk_car_vel_y_4: f32 = q_cs2*q_cs3;
let tmp_hk_car_vel_y_5: f32 = tmp_hk_car_vel_y_3 - tmp_hk_car_vel_y_4;
let tmp_hk_car_vel_y_6: f32 = q_cs0*q_cs3;
let tmp_hk_car_vel_y_7: f32 = q_cs1*q_cs2;
let tmp_hk_car_vel_y_8: f32 = tmp_hk_car_vel_y_6 + tmp_hk_car_vel_y_7;
let tmp_hk_car_vel_y_9: f32 = 2.0_f32*q_ns2*q_ns2;
let tmp_hk_car_vel_y_10: f32 = 2.0_f32*q_ns3*q_ns3 - 1.0_f32;
let tmp_hk_car_vel_y_11: f32 = tmp_hk_car_vel_y_10 + tmp_hk_car_vel_y_9;
let tmp_hk_car_vel_y_12: f32 = q_ns0*q_ns3;
let tmp_hk_car_vel_y_13: f32 = q_ns1*q_ns2;
let tmp_hk_car_vel_y_14: f32 = tmp_hk_car_vel_y_12 - tmp_hk_car_vel_y_13;
let tmp_hk_car_vel_y_15: f32 = 2.0_f32*q_cs3*q_cs3;
let tmp_hk_car_vel_y_16: f32 = 2.0_f32*q_cs1*q_cs1 - 1.0_f32;
let tmp_hk_car_vel_y_17: f32 = tmp_hk_car_vel_y_15 + tmp_hk_car_vel_y_16;
let tmp_hk_car_vel_y_18: f32 = tmp_hk_car_vel_y_11*tmp_hk_car_vel_y_8 - tmp_hk_car_vel_y_14*tmp_hk_car_vel_y_17 + 2.0_f32*tmp_hk_car_vel_y_2*tmp_hk_car_vel_y_5;
let tmp_hk_car_vel_y_19: f32 = tmp_hk_car_vel_y_12 + tmp_hk_car_vel_y_13;
let tmp_hk_car_vel_y_20: f32 = q_ns0*q_ns1;
let tmp_hk_car_vel_y_21: f32 = q_ns2*q_ns3;
let tmp_hk_car_vel_y_22: f32 = tmp_hk_car_vel_y_20 - tmp_hk_car_vel_y_21;
let tmp_hk_car_vel_y_23: f32 = 2.0_f32*q_ns1*q_ns1;
let tmp_hk_car_vel_y_24: f32 = tmp_hk_car_vel_y_10 + tmp_hk_car_vel_y_23;
let tmp_hk_car_vel_y_25: f32 = tmp_hk_car_vel_y_17*tmp_hk_car_vel_y_24 + 4.0_f32*tmp_hk_car_vel_y_19*tmp_hk_car_vel_y_8 + 4.0_f32*tmp_hk_car_vel_y_22*tmp_hk_car_vel_y_5;
let tmp_hk_car_vel_y_26: f32 = tmp_hk_car_vel_y_0 - tmp_hk_car_vel_y_1;
let tmp_hk_car_vel_y_27: f32 = tmp_hk_car_vel_y_20 + tmp_hk_car_vel_y_21;
let tmp_hk_car_vel_y_28: f32 = tmp_hk_car_vel_y_23 + tmp_hk_car_vel_y_9 - 1.0_f32;
let tmp_hk_car_vel_y_29: f32 = tmp_hk_car_vel_y_17*tmp_hk_car_vel_y_27 + 2.0_f32*tmp_hk_car_vel_y_26*tmp_hk_car_vel_y_8 - tmp_hk_car_vel_y_28*tmp_hk_car_vel_y_5;
let tmp_hk_car_vel_y_30: f32 = 2.0_f32*ve;
let tmp_hk_car_vel_y_31: f32 = tmp_hk_car_vel_y_25*vd + tmp_hk_car_vel_y_29*tmp_hk_car_vel_y_30;
let tmp_hk_car_vel_y_32: f32 = tmp_hk_car_vel_y_18*vd - tmp_hk_car_vel_y_29*vn;
let tmp_hk_car_vel_y_33: f32 = tmp_hk_car_vel_y_18*tmp_hk_car_vel_y_30 + tmp_hk_car_vel_y_25*vn;
let tmp_hk_car_vel_y_34: f32 = tmp_hk_car_vel_y_3 + tmp_hk_car_vel_y_4;
let tmp_hk_car_vel_y_35: f32 = q_cs0*q_cs2;
let tmp_hk_car_vel_y_36: f32 = q_cs1*q_cs3;
let tmp_hk_car_vel_y_37: f32 = tmp_hk_car_vel_y_35 - tmp_hk_car_vel_y_36;
let tmp_hk_car_vel_y_38: f32 = 2.0_f32*q_cs2*q_cs2;
let tmp_hk_car_vel_y_39: f32 = tmp_hk_car_vel_y_16 + tmp_hk_car_vel_y_38;
let tmp_hk_car_vel_y_40: f32 = tmp_hk_car_vel_y_30*(2.0_f32*tmp_hk_car_vel_y_19*tmp_hk_car_vel_y_37 - tmp_hk_car_vel_y_22*tmp_hk_car_vel_y_39 + tmp_hk_car_vel_y_24*tmp_hk_car_vel_y_34) - vd*(4.0_f32*tmp_hk_car_vel_y_26*tmp_hk_car_vel_y_37 + 4.0_f32*tmp_hk_car_vel_y_27*tmp_hk_car_vel_y_34 + tmp_hk_car_vel_y_28*tmp_hk_car_vel_y_39) + 2.0_f32*vn*(-tmp_hk_car_vel_y_11*tmp_hk_car_vel_y_37 + 2.0_f32*tmp_hk_car_vel_y_14*tmp_hk_car_vel_y_34 + tmp_hk_car_vel_y_2*tmp_hk_car_vel_y_39);
let tmp_hk_car_vel_y_41: f32 = tmp_hk_car_vel_y_6 - tmp_hk_car_vel_y_7;
let tmp_hk_car_vel_y_42: f32 = tmp_hk_car_vel_y_35 + tmp_hk_car_vel_y_36;
let tmp_hk_car_vel_y_43: f32 = tmp_hk_car_vel_y_15 + tmp_hk_car_vel_y_38 - 1.0_f32;
let tmp_hk_car_vel_y_44: f32 = -tmp_hk_car_vel_y_30*(tmp_hk_car_vel_y_19*tmp_hk_car_vel_y_43 + 2.0_f32*tmp_hk_car_vel_y_22*tmp_hk_car_vel_y_42 - tmp_hk_car_vel_y_24*tmp_hk_car_vel_y_41) - 2.0_f32*vd*(-tmp_hk_car_vel_y_26*tmp_hk_car_vel_y_43 + 2.0_f32*tmp_hk_car_vel_y_27*tmp_hk_car_vel_y_41 + tmp_hk_car_vel_y_28*tmp_hk_car_vel_y_42) + vn*(tmp_hk_car_vel_y_11*tmp_hk_car_vel_y_43 + 4.0_f32*tmp_hk_car_vel_y_14*tmp_hk_car_vel_y_41 + 4.0_f32*tmp_hk_car_vel_y_2*tmp_hk_car_vel_y_42);
let tmp_hk_car_vel_y_45: f32 = 2.0_f32*tmp_hk_car_vel_y_18;
let tmp_hk_car_vel_y_46: f32 = 2.0_f32*tmp_hk_car_vel_y_29;
let tmp_hk_car_vel_y_47: f32 = 2.0_f32*tmp_hk_car_vel_y_32;
let tmp_hk_car_vel_y_48: f32 = -P[3][4]*tmp_hk_car_vel_y_45 + P[4][15]*tmp_hk_car_vel_y_40 + P[4][17]*tmp_hk_car_vel_y_44 + P[4][4]*tmp_hk_car_vel_y_25 - P[4][5]*tmp_hk_car_vel_y_46 + P[4][6]*tmp_hk_car_vel_y_31 + P[4][7]*tmp_hk_car_vel_y_47 - P[4][8]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_49: f32 = P[3][15]*tmp_hk_car_vel_y_40 + P[3][17]*tmp_hk_car_vel_y_44 - P[3][3]*tmp_hk_car_vel_y_45 + P[3][4]*tmp_hk_car_vel_y_25 - P[3][5]*tmp_hk_car_vel_y_46 + P[3][6]*tmp_hk_car_vel_y_31 + P[3][7]*tmp_hk_car_vel_y_47 - P[3][8]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_50: f32 = -P[3][5]*tmp_hk_car_vel_y_45 + P[4][5]*tmp_hk_car_vel_y_25 + P[5][15]*tmp_hk_car_vel_y_40 + P[5][17]*tmp_hk_car_vel_y_44 - P[5][5]*tmp_hk_car_vel_y_46 + P[5][6]*tmp_hk_car_vel_y_31 + P[5][7]*tmp_hk_car_vel_y_47 - P[5][8]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_51: f32 = -P[3][6]*tmp_hk_car_vel_y_45 + P[4][6]*tmp_hk_car_vel_y_25 - P[5][6]*tmp_hk_car_vel_y_46 + P[6][15]*tmp_hk_car_vel_y_40 + P[6][17]*tmp_hk_car_vel_y_44 + P[6][6]*tmp_hk_car_vel_y_31 + P[6][7]*tmp_hk_car_vel_y_47 - P[6][8]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_52: f32 = -P[3][7]*tmp_hk_car_vel_y_45 + P[4][7]*tmp_hk_car_vel_y_25 - P[5][7]*tmp_hk_car_vel_y_46 + P[6][7]*tmp_hk_car_vel_y_31 + P[7][15]*tmp_hk_car_vel_y_40 + P[7][17]*tmp_hk_car_vel_y_44 + P[7][7]*tmp_hk_car_vel_y_47 - P[7][8]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_53: f32 = -P[3][8]*tmp_hk_car_vel_y_45 + P[4][8]*tmp_hk_car_vel_y_25 - P[5][8]*tmp_hk_car_vel_y_46 + P[6][8]*tmp_hk_car_vel_y_31 + P[7][8]*tmp_hk_car_vel_y_47 + P[8][15]*tmp_hk_car_vel_y_40 + P[8][17]*tmp_hk_car_vel_y_44 - P[8][8]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_54: f32 = P[15][17]*tmp_hk_car_vel_y_40 + P[17][17]*tmp_hk_car_vel_y_44 - P[3][17]*tmp_hk_car_vel_y_45 + P[4][17]*tmp_hk_car_vel_y_25 - P[5][17]*tmp_hk_car_vel_y_46 + P[6][17]*tmp_hk_car_vel_y_31 + P[7][17]*tmp_hk_car_vel_y_47 - P[8][17]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_55: f32 = P[15][15]*tmp_hk_car_vel_y_40 + P[15][17]*tmp_hk_car_vel_y_44 - P[3][15]*tmp_hk_car_vel_y_45 + P[4][15]*tmp_hk_car_vel_y_25 - P[5][15]*tmp_hk_car_vel_y_46 + P[6][15]*tmp_hk_car_vel_y_31 + P[7][15]*tmp_hk_car_vel_y_47 - P[8][15]*tmp_hk_car_vel_y_33;
let tmp_hk_car_vel_y_56: f32 = R_CAR_VEL + tmp_hk_car_vel_y_25*tmp_hk_car_vel_y_48 + tmp_hk_car_vel_y_31*tmp_hk_car_vel_y_51 - tmp_hk_car_vel_y_33*tmp_hk_car_vel_y_53 + tmp_hk_car_vel_y_40*tmp_hk_car_vel_y_55 + tmp_hk_car_vel_y_44*tmp_hk_car_vel_y_54 - tmp_hk_car_vel_y_45*tmp_hk_car_vel_y_49 - tmp_hk_car_vel_y_46*tmp_hk_car_vel_y_50 + tmp_hk_car_vel_y_47*tmp_hk_car_vel_y_52;
let tmp_hk_car_vel_y_57: f32 = 1.0_f32/tmp_hk_car_vel_y_56;


// Observation Jacobians
H[3] = -2.0_f32*tmp_hk_car_vel_y_18;
H[4] = tmp_hk_car_vel_y_25;
H[5] = -2.0_f32*tmp_hk_car_vel_y_29;
H[6] = tmp_hk_car_vel_y_31;
H[7] = 2.0_f32*tmp_hk_car_vel_y_32;
H[8] = -tmp_hk_car_vel_y_33;
H[15] = tmp_hk_car_vel_y_40;
H[17] = tmp_hk_car_vel_y_44;


// Kalman gains
K[0] = tmp_hk_car_vel_y_57*(P[0][15]*tmp_hk_car_vel_y_40 + P[0][17]*tmp_hk_car_vel_y_44 - P[0][3]*tmp_hk_car_vel_y_45 + P[0][4]*tmp_hk_car_vel_y_25 - P[0][5]*tmp_hk_car_vel_y_46 + P[0][6]*tmp_hk_car_vel_y_31 + P[0][7]*tmp_hk_car_vel_y_47 - P[0][8]*tmp_hk_car_vel_y_33);
K[1] = tmp_hk_car_vel_y_57*(P[1][15]*tmp_hk_car_vel_y_40 + P[1][17]*tmp_hk_car_vel_y_44 - P[1][3]*tmp_hk_car_vel_y_45 + P[1][4]*tmp_hk_car_vel_y_25 - P[1][5]*tmp_hk_car_vel_y_46 + P[1][6]*tmp_hk_car_vel_y_31 + P[1][7]*tmp_hk_car_vel_y_47 - P[1][8]*tmp_hk_car_vel_y_33);
K[2] = tmp_hk_car_vel_y_57*(P[2][15]*tmp_hk_car_vel_y_40 + P[2][17]*tmp_hk_car_vel_y_44 - P[2][3]*tmp_hk_car_vel_y_45 + P[2][4]*tmp_hk_car_vel_y_25 - P[2][5]*tmp_hk_car_vel_y_46 + P[2][6]*tmp_hk_car_vel_y_31 + P[2][7]*tmp_hk_car_vel_y_47 - P[2][8]*tmp_hk_car_vel_y_33);
K[3] = tmp_hk_car_vel_y_49*tmp_hk_car_vel_y_57;
K[4] = tmp_hk_car_vel_y_48*tmp_hk_car_vel_y_57;
K[5] = tmp_hk_car_vel_y_50*tmp_hk_car_vel_y_57;
K[6] = tmp_hk_car_vel_y_51*tmp_hk_car_vel_y_57;
K[7] = tmp_hk_car_vel_y_52*tmp_hk_car_vel_y_57;
K[8] = tmp_hk_car_vel_y_53*tmp_hk_car_vel_y_57;
K[9] = tmp_hk_car_vel_y_57*(-P[3][9]*tmp_hk_car_vel_y_45 + P[4][9]*tmp_hk_car_vel_y_25 - P[5][9]*tmp_hk_car_vel_y_46 + P[6][9]*tmp_hk_car_vel_y_31 + P[7][9]*tmp_hk_car_vel_y_47 - P[8][9]*tmp_hk_car_vel_y_33 + P[9][15]*tmp_hk_car_vel_y_40 + P[9][17]*tmp_hk_car_vel_y_44);
K[10] = tmp_hk_car_vel_y_57*(P[10][15]*tmp_hk_car_vel_y_40 + P[10][17]*tmp_hk_car_vel_y_44 - P[3][10]*tmp_hk_car_vel_y_45 + P[4][10]*tmp_hk_car_vel_y_25 - P[5][10]*tmp_hk_car_vel_y_46 + P[6][10]*tmp_hk_car_vel_y_31 + P[7][10]*tmp_hk_car_vel_y_47 - P[8][10]*tmp_hk_car_vel_y_33);
K[11] = tmp_hk_car_vel_y_57*(P[11][15]*tmp_hk_car_vel_y_40 + P[11][17]*tmp_hk_car_vel_y_44 - P[3][11]*tmp_hk_car_vel_y_45 + P[4][11]*tmp_hk_car_vel_y_25 - P[5][11]*tmp_hk_car_vel_y_46 + P[6][11]*tmp_hk_car_vel_y_31 + P[7][11]*tmp_hk_car_vel_y_47 - P[8][11]*tmp_hk_car_vel_y_33);
K[12] = tmp_hk_car_vel_y_57*(P[12][15]*tmp_hk_car_vel_y_40 + P[12][17]*tmp_hk_car_vel_y_44 - P[3][12]*tmp_hk_car_vel_y_45 + P[4][12]*tmp_hk_car_vel_y_25 - P[5][12]*tmp_hk_car_vel_y_46 + P[6][12]*tmp_hk_car_vel_y_31 + P[7][12]*tmp_hk_car_vel_y_47 - P[8][12]*tmp_hk_car_vel_y_33);
K[13] = tmp_hk_car_vel_y_57*(P[13][15]*tmp_hk_car_vel_y_40 + P[13][17]*tmp_hk_car_vel_y_44 - P[3][13]*tmp_hk_car_vel_y_45 + P[4][13]*tmp_hk_car_vel_y_25 - P[5][13]*tmp_hk_car_vel_y_46 + P[6][13]*tmp_hk_car_vel_y_31 + P[7][13]*tmp_hk_car_vel_y_47 - P[8][13]*tmp_hk_car_vel_y_33);
K[14] = tmp_hk_car_vel_y_57*(P[14][15]*tmp_hk_car_vel_y_40 + P[14][17]*tmp_hk_car_vel_y_44 - P[3][14]*tmp_hk_car_vel_y_45 + P[4][14]*tmp_hk_car_vel_y_25 - P[5][14]*tmp_hk_car_vel_y_46 + P[6][14]*tmp_hk_car_vel_y_31 + P[7][14]*tmp_hk_car_vel_y_47 - P[8][14]*tmp_hk_car_vel_y_33);
K[15] = tmp_hk_car_vel_y_55*tmp_hk_car_vel_y_57;
K[16] = tmp_hk_car_vel_y_57*(P[15][16]*tmp_hk_car_vel_y_40 + P[16][17]*tmp_hk_car_vel_y_44 - P[3][16]*tmp_hk_car_vel_y_45 + P[4][16]*tmp_hk_car_vel_y_25 - P[5][16]*tmp_hk_car_vel_y_46 + P[6][16]*tmp_hk_car_vel_y_31 + P[7][16]*tmp_hk_car_vel_y_47 - P[8][16]*tmp_hk_car_vel_y_33);
K[17] = tmp_hk_car_vel_y_54*tmp_hk_car_vel_y_57;


// Innovation Variance
S = tmp_hk_car_vel_y_56;
}
