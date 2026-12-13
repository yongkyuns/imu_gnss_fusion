{
// Sub Expressions
let tmp_hk_car_vel_z_0: f32 = q_cs0*q_cs1;
let tmp_hk_car_vel_z_1: f32 = q_cs2*q_cs3;
let tmp_hk_car_vel_z_2: f32 = tmp_hk_car_vel_z_0 + tmp_hk_car_vel_z_1;
let tmp_hk_car_vel_z_3: f32 = q_ns0*q_ns3;
let tmp_hk_car_vel_z_4: f32 = q_ns1*q_ns2;
let tmp_hk_car_vel_z_5: f32 = tmp_hk_car_vel_z_3 - tmp_hk_car_vel_z_4;
let tmp_hk_car_vel_z_6: f32 = q_ns0*q_ns2;
let tmp_hk_car_vel_z_7: f32 = q_ns1*q_ns3;
let tmp_hk_car_vel_z_8: f32 = tmp_hk_car_vel_z_6 + tmp_hk_car_vel_z_7;
let tmp_hk_car_vel_z_9: f32 = 2.0_f32*q_cs2*q_cs2;
let tmp_hk_car_vel_z_10: f32 = 2.0_f32*q_cs1*q_cs1 - 1.0_f32;
let tmp_hk_car_vel_z_11: f32 = tmp_hk_car_vel_z_10 + tmp_hk_car_vel_z_9;
let tmp_hk_car_vel_z_12: f32 = q_cs0*q_cs2;
let tmp_hk_car_vel_z_13: f32 = q_cs1*q_cs3;
let tmp_hk_car_vel_z_14: f32 = tmp_hk_car_vel_z_12 - tmp_hk_car_vel_z_13;
let tmp_hk_car_vel_z_15: f32 = 2.0_f32*q_ns2*q_ns2;
let tmp_hk_car_vel_z_16: f32 = 2.0_f32*q_ns3*q_ns3 - 1.0_f32;
let tmp_hk_car_vel_z_17: f32 = tmp_hk_car_vel_z_15 + tmp_hk_car_vel_z_16;
let tmp_hk_car_vel_z_18: f32 = tmp_hk_car_vel_z_11*tmp_hk_car_vel_z_8 - tmp_hk_car_vel_z_14*tmp_hk_car_vel_z_17 + 2.0_f32*tmp_hk_car_vel_z_2*tmp_hk_car_vel_z_5;
let tmp_hk_car_vel_z_19: f32 = tmp_hk_car_vel_z_3 + tmp_hk_car_vel_z_4;
let tmp_hk_car_vel_z_20: f32 = 2.0_f32*q_ns1*q_ns1;
let tmp_hk_car_vel_z_21: f32 = tmp_hk_car_vel_z_16 + tmp_hk_car_vel_z_20;
let tmp_hk_car_vel_z_22: f32 = q_ns0*q_ns1;
let tmp_hk_car_vel_z_23: f32 = q_ns2*q_ns3;
let tmp_hk_car_vel_z_24: f32 = tmp_hk_car_vel_z_22 - tmp_hk_car_vel_z_23;
let tmp_hk_car_vel_z_25: f32 = -tmp_hk_car_vel_z_11*tmp_hk_car_vel_z_24 + 2.0_f32*tmp_hk_car_vel_z_14*tmp_hk_car_vel_z_19 + tmp_hk_car_vel_z_2*tmp_hk_car_vel_z_21;
let tmp_hk_car_vel_z_26: f32 = tmp_hk_car_vel_z_22 + tmp_hk_car_vel_z_23;
let tmp_hk_car_vel_z_27: f32 = tmp_hk_car_vel_z_6 - tmp_hk_car_vel_z_7;
let tmp_hk_car_vel_z_28: f32 = tmp_hk_car_vel_z_15 + tmp_hk_car_vel_z_20 - 1.0_f32;
let tmp_hk_car_vel_z_29: f32 = tmp_hk_car_vel_z_11*tmp_hk_car_vel_z_28 + 4.0_f32*tmp_hk_car_vel_z_14*tmp_hk_car_vel_z_27 + 4.0_f32*tmp_hk_car_vel_z_2*tmp_hk_car_vel_z_26;
let tmp_hk_car_vel_z_30: f32 = 2.0_f32*vd;
let tmp_hk_car_vel_z_31: f32 = tmp_hk_car_vel_z_25*tmp_hk_car_vel_z_30 + tmp_hk_car_vel_z_29*ve;
let tmp_hk_car_vel_z_32: f32 = tmp_hk_car_vel_z_18*tmp_hk_car_vel_z_30 + tmp_hk_car_vel_z_29*vn;
let tmp_hk_car_vel_z_33: f32 = -tmp_hk_car_vel_z_18*ve + tmp_hk_car_vel_z_25*vn;
let tmp_hk_car_vel_z_34: f32 = q_cs0*q_cs3;
let tmp_hk_car_vel_z_35: f32 = q_cs1*q_cs2;
let tmp_hk_car_vel_z_36: f32 = tmp_hk_car_vel_z_34 + tmp_hk_car_vel_z_35;
let tmp_hk_car_vel_z_37: f32 = 2.0_f32*q_cs3*q_cs3;
let tmp_hk_car_vel_z_38: f32 = tmp_hk_car_vel_z_10 + tmp_hk_car_vel_z_37;
let tmp_hk_car_vel_z_39: f32 = tmp_hk_car_vel_z_0 - tmp_hk_car_vel_z_1;
let tmp_hk_car_vel_z_40: f32 = -tmp_hk_car_vel_z_30*(tmp_hk_car_vel_z_26*tmp_hk_car_vel_z_38 + 2.0_f32*tmp_hk_car_vel_z_27*tmp_hk_car_vel_z_36 - tmp_hk_car_vel_z_28*tmp_hk_car_vel_z_39) + ve*(4.0_f32*tmp_hk_car_vel_z_19*tmp_hk_car_vel_z_36 + tmp_hk_car_vel_z_21*tmp_hk_car_vel_z_38 + 4.0_f32*tmp_hk_car_vel_z_24*tmp_hk_car_vel_z_39) - 2.0_f32*vn*(tmp_hk_car_vel_z_17*tmp_hk_car_vel_z_36 - tmp_hk_car_vel_z_38*tmp_hk_car_vel_z_5 + 2.0_f32*tmp_hk_car_vel_z_39*tmp_hk_car_vel_z_8);
let tmp_hk_car_vel_z_41: f32 = tmp_hk_car_vel_z_34 - tmp_hk_car_vel_z_35;
let tmp_hk_car_vel_z_42: f32 = tmp_hk_car_vel_z_12 + tmp_hk_car_vel_z_13;
let tmp_hk_car_vel_z_43: f32 = tmp_hk_car_vel_z_37 + tmp_hk_car_vel_z_9 - 1.0_f32;
let tmp_hk_car_vel_z_44: f32 = tmp_hk_car_vel_z_30*(2.0_f32*tmp_hk_car_vel_z_26*tmp_hk_car_vel_z_41 - tmp_hk_car_vel_z_27*tmp_hk_car_vel_z_43 + tmp_hk_car_vel_z_28*tmp_hk_car_vel_z_42) + 2.0_f32*ve*(tmp_hk_car_vel_z_19*tmp_hk_car_vel_z_43 - tmp_hk_car_vel_z_21*tmp_hk_car_vel_z_41 + 2.0_f32*tmp_hk_car_vel_z_24*tmp_hk_car_vel_z_42) - vn*(tmp_hk_car_vel_z_17*tmp_hk_car_vel_z_43 + 4.0_f32*tmp_hk_car_vel_z_41*tmp_hk_car_vel_z_5 + 4.0_f32*tmp_hk_car_vel_z_42*tmp_hk_car_vel_z_8);
let tmp_hk_car_vel_z_45: f32 = 2.0_f32*tmp_hk_car_vel_z_18;
let tmp_hk_car_vel_z_46: f32 = 2.0_f32*tmp_hk_car_vel_z_25;
let tmp_hk_car_vel_z_47: f32 = 2.0_f32*tmp_hk_car_vel_z_33;
let tmp_hk_car_vel_z_48: f32 = -P[3][5]*tmp_hk_car_vel_z_45 - P[4][5]*tmp_hk_car_vel_z_46 + P[5][15]*tmp_hk_car_vel_z_40 + P[5][16]*tmp_hk_car_vel_z_44 + P[5][5]*tmp_hk_car_vel_z_29 - P[5][6]*tmp_hk_car_vel_z_31 + P[5][7]*tmp_hk_car_vel_z_32 + P[5][8]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_49: f32 = P[3][15]*tmp_hk_car_vel_z_40 + P[3][16]*tmp_hk_car_vel_z_44 - P[3][3]*tmp_hk_car_vel_z_45 - P[3][4]*tmp_hk_car_vel_z_46 + P[3][5]*tmp_hk_car_vel_z_29 - P[3][6]*tmp_hk_car_vel_z_31 + P[3][7]*tmp_hk_car_vel_z_32 + P[3][8]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_50: f32 = -P[3][4]*tmp_hk_car_vel_z_45 + P[4][15]*tmp_hk_car_vel_z_40 + P[4][16]*tmp_hk_car_vel_z_44 - P[4][4]*tmp_hk_car_vel_z_46 + P[4][5]*tmp_hk_car_vel_z_29 - P[4][6]*tmp_hk_car_vel_z_31 + P[4][7]*tmp_hk_car_vel_z_32 + P[4][8]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_51: f32 = -P[3][7]*tmp_hk_car_vel_z_45 - P[4][7]*tmp_hk_car_vel_z_46 + P[5][7]*tmp_hk_car_vel_z_29 - P[6][7]*tmp_hk_car_vel_z_31 + P[7][15]*tmp_hk_car_vel_z_40 + P[7][16]*tmp_hk_car_vel_z_44 + P[7][7]*tmp_hk_car_vel_z_32 + P[7][8]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_52: f32 = -P[3][6]*tmp_hk_car_vel_z_45 - P[4][6]*tmp_hk_car_vel_z_46 + P[5][6]*tmp_hk_car_vel_z_29 + P[6][15]*tmp_hk_car_vel_z_40 + P[6][16]*tmp_hk_car_vel_z_44 - P[6][6]*tmp_hk_car_vel_z_31 + P[6][7]*tmp_hk_car_vel_z_32 + P[6][8]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_53: f32 = -P[3][8]*tmp_hk_car_vel_z_45 - P[4][8]*tmp_hk_car_vel_z_46 + P[5][8]*tmp_hk_car_vel_z_29 - P[6][8]*tmp_hk_car_vel_z_31 + P[7][8]*tmp_hk_car_vel_z_32 + P[8][15]*tmp_hk_car_vel_z_40 + P[8][16]*tmp_hk_car_vel_z_44 + P[8][8]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_54: f32 = P[15][15]*tmp_hk_car_vel_z_40 + P[15][16]*tmp_hk_car_vel_z_44 - P[3][15]*tmp_hk_car_vel_z_45 - P[4][15]*tmp_hk_car_vel_z_46 + P[5][15]*tmp_hk_car_vel_z_29 - P[6][15]*tmp_hk_car_vel_z_31 + P[7][15]*tmp_hk_car_vel_z_32 + P[8][15]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_55: f32 = P[15][16]*tmp_hk_car_vel_z_40 + P[16][16]*tmp_hk_car_vel_z_44 - P[3][16]*tmp_hk_car_vel_z_45 - P[4][16]*tmp_hk_car_vel_z_46 + P[5][16]*tmp_hk_car_vel_z_29 - P[6][16]*tmp_hk_car_vel_z_31 + P[7][16]*tmp_hk_car_vel_z_32 + P[8][16]*tmp_hk_car_vel_z_47;
let tmp_hk_car_vel_z_56: f32 = R_CAR_VEL + tmp_hk_car_vel_z_29*tmp_hk_car_vel_z_48 - tmp_hk_car_vel_z_31*tmp_hk_car_vel_z_52 + tmp_hk_car_vel_z_32*tmp_hk_car_vel_z_51 + tmp_hk_car_vel_z_40*tmp_hk_car_vel_z_54 + tmp_hk_car_vel_z_44*tmp_hk_car_vel_z_55 - tmp_hk_car_vel_z_45*tmp_hk_car_vel_z_49 - tmp_hk_car_vel_z_46*tmp_hk_car_vel_z_50 + tmp_hk_car_vel_z_47*tmp_hk_car_vel_z_53;
let tmp_hk_car_vel_z_57: f32 = 1.0_f32/tmp_hk_car_vel_z_56;


// Observation Jacobians
H[3] = -2.0_f32*tmp_hk_car_vel_z_18;
H[4] = -2.0_f32*tmp_hk_car_vel_z_25;
H[5] = tmp_hk_car_vel_z_29;
H[6] = -tmp_hk_car_vel_z_31;
H[7] = tmp_hk_car_vel_z_32;
H[8] = 2.0_f32*tmp_hk_car_vel_z_33;
H[15] = tmp_hk_car_vel_z_40;
H[16] = tmp_hk_car_vel_z_44;


// Kalman gains
K[0] = tmp_hk_car_vel_z_57*(P[0][15]*tmp_hk_car_vel_z_40 + P[0][16]*tmp_hk_car_vel_z_44 - P[0][3]*tmp_hk_car_vel_z_45 - P[0][4]*tmp_hk_car_vel_z_46 + P[0][5]*tmp_hk_car_vel_z_29 - P[0][6]*tmp_hk_car_vel_z_31 + P[0][7]*tmp_hk_car_vel_z_32 + P[0][8]*tmp_hk_car_vel_z_47);
K[1] = tmp_hk_car_vel_z_57*(P[1][15]*tmp_hk_car_vel_z_40 + P[1][16]*tmp_hk_car_vel_z_44 - P[1][3]*tmp_hk_car_vel_z_45 - P[1][4]*tmp_hk_car_vel_z_46 + P[1][5]*tmp_hk_car_vel_z_29 - P[1][6]*tmp_hk_car_vel_z_31 + P[1][7]*tmp_hk_car_vel_z_32 + P[1][8]*tmp_hk_car_vel_z_47);
K[2] = tmp_hk_car_vel_z_57*(P[2][15]*tmp_hk_car_vel_z_40 + P[2][16]*tmp_hk_car_vel_z_44 - P[2][3]*tmp_hk_car_vel_z_45 - P[2][4]*tmp_hk_car_vel_z_46 + P[2][5]*tmp_hk_car_vel_z_29 - P[2][6]*tmp_hk_car_vel_z_31 + P[2][7]*tmp_hk_car_vel_z_32 + P[2][8]*tmp_hk_car_vel_z_47);
K[3] = tmp_hk_car_vel_z_49*tmp_hk_car_vel_z_57;
K[4] = tmp_hk_car_vel_z_50*tmp_hk_car_vel_z_57;
K[5] = tmp_hk_car_vel_z_48*tmp_hk_car_vel_z_57;
K[6] = tmp_hk_car_vel_z_52*tmp_hk_car_vel_z_57;
K[7] = tmp_hk_car_vel_z_51*tmp_hk_car_vel_z_57;
K[8] = tmp_hk_car_vel_z_53*tmp_hk_car_vel_z_57;
K[9] = tmp_hk_car_vel_z_57*(-P[3][9]*tmp_hk_car_vel_z_45 - P[4][9]*tmp_hk_car_vel_z_46 + P[5][9]*tmp_hk_car_vel_z_29 - P[6][9]*tmp_hk_car_vel_z_31 + P[7][9]*tmp_hk_car_vel_z_32 + P[8][9]*tmp_hk_car_vel_z_47 + P[9][15]*tmp_hk_car_vel_z_40 + P[9][16]*tmp_hk_car_vel_z_44);
K[10] = tmp_hk_car_vel_z_57*(P[10][15]*tmp_hk_car_vel_z_40 + P[10][16]*tmp_hk_car_vel_z_44 - P[3][10]*tmp_hk_car_vel_z_45 - P[4][10]*tmp_hk_car_vel_z_46 + P[5][10]*tmp_hk_car_vel_z_29 - P[6][10]*tmp_hk_car_vel_z_31 + P[7][10]*tmp_hk_car_vel_z_32 + P[8][10]*tmp_hk_car_vel_z_47);
K[11] = tmp_hk_car_vel_z_57*(P[11][15]*tmp_hk_car_vel_z_40 + P[11][16]*tmp_hk_car_vel_z_44 - P[3][11]*tmp_hk_car_vel_z_45 - P[4][11]*tmp_hk_car_vel_z_46 + P[5][11]*tmp_hk_car_vel_z_29 - P[6][11]*tmp_hk_car_vel_z_31 + P[7][11]*tmp_hk_car_vel_z_32 + P[8][11]*tmp_hk_car_vel_z_47);
K[12] = tmp_hk_car_vel_z_57*(P[12][15]*tmp_hk_car_vel_z_40 + P[12][16]*tmp_hk_car_vel_z_44 - P[3][12]*tmp_hk_car_vel_z_45 - P[4][12]*tmp_hk_car_vel_z_46 + P[5][12]*tmp_hk_car_vel_z_29 - P[6][12]*tmp_hk_car_vel_z_31 + P[7][12]*tmp_hk_car_vel_z_32 + P[8][12]*tmp_hk_car_vel_z_47);
K[13] = tmp_hk_car_vel_z_57*(P[13][15]*tmp_hk_car_vel_z_40 + P[13][16]*tmp_hk_car_vel_z_44 - P[3][13]*tmp_hk_car_vel_z_45 - P[4][13]*tmp_hk_car_vel_z_46 + P[5][13]*tmp_hk_car_vel_z_29 - P[6][13]*tmp_hk_car_vel_z_31 + P[7][13]*tmp_hk_car_vel_z_32 + P[8][13]*tmp_hk_car_vel_z_47);
K[14] = tmp_hk_car_vel_z_57*(P[14][15]*tmp_hk_car_vel_z_40 + P[14][16]*tmp_hk_car_vel_z_44 - P[3][14]*tmp_hk_car_vel_z_45 - P[4][14]*tmp_hk_car_vel_z_46 + P[5][14]*tmp_hk_car_vel_z_29 - P[6][14]*tmp_hk_car_vel_z_31 + P[7][14]*tmp_hk_car_vel_z_32 + P[8][14]*tmp_hk_car_vel_z_47);
K[15] = tmp_hk_car_vel_z_54*tmp_hk_car_vel_z_57;
K[16] = tmp_hk_car_vel_z_55*tmp_hk_car_vel_z_57;
K[17] = tmp_hk_car_vel_z_57*(P[15][17]*tmp_hk_car_vel_z_40 + P[16][17]*tmp_hk_car_vel_z_44 - P[3][17]*tmp_hk_car_vel_z_45 - P[4][17]*tmp_hk_car_vel_z_46 + P[5][17]*tmp_hk_car_vel_z_29 - P[6][17]*tmp_hk_car_vel_z_31 + P[7][17]*tmp_hk_car_vel_z_32 + P[8][17]*tmp_hk_car_vel_z_47);


// Innovation Variance
S = tmp_hk_car_vel_z_56;
}
