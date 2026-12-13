{
// Sub Expressions
let tmp_hk_roll_prior_0: f32 = q_cs0*q_cs1;
let tmp_hk_roll_prior_1: f32 = q_cs2*q_cs3;
let tmp_hk_roll_prior_2: f32 = tmp_hk_roll_prior_0 + tmp_hk_roll_prior_1;
let tmp_hk_roll_prior_3: f32 = q_ns0*q_ns1;
let tmp_hk_roll_prior_4: f32 = q_ns2*q_ns3;
let tmp_hk_roll_prior_5: f32 = tmp_hk_roll_prior_3 + tmp_hk_roll_prior_4;
let tmp_hk_roll_prior_6: f32 = q_cs0*q_cs2;
let tmp_hk_roll_prior_7: f32 = q_cs1*q_cs3;
let tmp_hk_roll_prior_8: f32 = tmp_hk_roll_prior_6 - tmp_hk_roll_prior_7;
let tmp_hk_roll_prior_9: f32 = q_ns0*q_ns2;
let tmp_hk_roll_prior_10: f32 = q_ns1*q_ns3;
let tmp_hk_roll_prior_11: f32 = -tmp_hk_roll_prior_10 + tmp_hk_roll_prior_9;
let tmp_hk_roll_prior_12: f32 = 2.0_f32*q_cs2*q_cs2;
let tmp_hk_roll_prior_13: f32 = 2.0_f32*q_cs1*q_cs1 - 1.0_f32;
let tmp_hk_roll_prior_14: f32 = tmp_hk_roll_prior_12 + tmp_hk_roll_prior_13;
let tmp_hk_roll_prior_15: f32 = 2.0_f32*q_ns2*q_ns2;
let tmp_hk_roll_prior_16: f32 = 2.0_f32*q_ns1*q_ns1 - 1.0_f32;
let tmp_hk_roll_prior_17: f32 = tmp_hk_roll_prior_15 + tmp_hk_roll_prior_16;
let tmp_hk_roll_prior_18: f32 = 4.0_f32*tmp_hk_roll_prior_11*tmp_hk_roll_prior_8 + tmp_hk_roll_prior_14*tmp_hk_roll_prior_17 + 4.0_f32*tmp_hk_roll_prior_2*tmp_hk_roll_prior_5;
let tmp_hk_roll_prior_19: f32 = tmp_hk_roll_prior_18*tmp_hk_roll_prior_18;
let tmp_hk_roll_prior_20: f32 = q_cs0*q_cs3;
let tmp_hk_roll_prior_21: f32 = q_cs1*q_cs2;
let tmp_hk_roll_prior_22: f32 = tmp_hk_roll_prior_20 + tmp_hk_roll_prior_21;
let tmp_hk_roll_prior_23: f32 = 2.0_f32*tmp_hk_roll_prior_22;
let tmp_hk_roll_prior_24: f32 = 2.0_f32*q_cs3*q_cs3;
let tmp_hk_roll_prior_25: f32 = tmp_hk_roll_prior_13 + tmp_hk_roll_prior_24;
let tmp_hk_roll_prior_26: f32 = tmp_hk_roll_prior_0 - tmp_hk_roll_prior_1;
let tmp_hk_roll_prior_27: f32 = tmp_hk_roll_prior_11*tmp_hk_roll_prior_23 - tmp_hk_roll_prior_17*tmp_hk_roll_prior_26 + tmp_hk_roll_prior_25*tmp_hk_roll_prior_5;
let tmp_hk_roll_prior_28: f32 = -tmp_hk_roll_prior_27;
let tmp_hk_roll_prior_29: f32 = 1.0_f32/(tmp_hk_roll_prior_19 + 4.0_f32*tmp_hk_roll_prior_28*tmp_hk_roll_prior_28);
let tmp_hk_roll_prior_30: f32 = q_ns0*q_ns3;
let tmp_hk_roll_prior_31: f32 = q_ns1*q_ns2;
let tmp_hk_roll_prior_32: f32 = tmp_hk_roll_prior_30 + tmp_hk_roll_prior_31;
let tmp_hk_roll_prior_33: f32 = 2.0_f32*q_ns3*q_ns3;
let tmp_hk_roll_prior_34: f32 = tmp_hk_roll_prior_16 + tmp_hk_roll_prior_33;
let tmp_hk_roll_prior_35: f32 = tmp_hk_roll_prior_3 - tmp_hk_roll_prior_4;
let tmp_hk_roll_prior_36: f32 = -tmp_hk_roll_prior_11*tmp_hk_roll_prior_23 + tmp_hk_roll_prior_17*tmp_hk_roll_prior_26 - tmp_hk_roll_prior_25*tmp_hk_roll_prior_5;
let tmp_hk_roll_prior_37: f32 = 4.0_f32*tmp_hk_roll_prior_36;
let tmp_hk_roll_prior_38: f32 = -tmp_hk_roll_prior_18*(4.0_f32*tmp_hk_roll_prior_22*tmp_hk_roll_prior_32 + tmp_hk_roll_prior_25*tmp_hk_roll_prior_34 + 4.0_f32*tmp_hk_roll_prior_26*tmp_hk_roll_prior_35) + tmp_hk_roll_prior_37*(tmp_hk_roll_prior_14*tmp_hk_roll_prior_35 - tmp_hk_roll_prior_2*tmp_hk_roll_prior_34 - 2.0_f32*tmp_hk_roll_prior_32*tmp_hk_roll_prior_8);
let tmp_hk_roll_prior_39: f32 = tmp_hk_roll_prior_30 - tmp_hk_roll_prior_31;
let tmp_hk_roll_prior_40: f32 = tmp_hk_roll_prior_10 + tmp_hk_roll_prior_9;
let tmp_hk_roll_prior_41: f32 = tmp_hk_roll_prior_15 + tmp_hk_roll_prior_33 - 1.0_f32;
let tmp_hk_roll_prior_42: f32 = -tmp_hk_roll_prior_18*(tmp_hk_roll_prior_22*tmp_hk_roll_prior_41 - tmp_hk_roll_prior_25*tmp_hk_roll_prior_39 + 2.0_f32*tmp_hk_roll_prior_26*tmp_hk_roll_prior_40) + 2.0_f32*tmp_hk_roll_prior_36*(tmp_hk_roll_prior_14*tmp_hk_roll_prior_40 + 2.0_f32*tmp_hk_roll_prior_2*tmp_hk_roll_prior_39 - tmp_hk_roll_prior_41*tmp_hk_roll_prior_8);
let tmp_hk_roll_prior_43: f32 = 2.0_f32*tmp_hk_roll_prior_29;
let tmp_hk_roll_prior_44: f32 = tmp_hk_roll_prior_29*(tmp_hk_roll_prior_19 + tmp_hk_roll_prior_28*tmp_hk_roll_prior_37);
let tmp_hk_roll_prior_45: f32 = (-tmp_hk_roll_prior_11*(tmp_hk_roll_prior_12 + tmp_hk_roll_prior_24 - 1.0_f32) + tmp_hk_roll_prior_17*(tmp_hk_roll_prior_6 + tmp_hk_roll_prior_7) + 2.0_f32*tmp_hk_roll_prior_5*(tmp_hk_roll_prior_20 - tmp_hk_roll_prior_21))/(tmp_hk_roll_prior_19 + 4.0_f32*tmp_hk_roll_prior_27*tmp_hk_roll_prior_27);
let tmp_hk_roll_prior_46: f32 = 4.0_f32*tmp_hk_roll_prior_28*tmp_hk_roll_prior_45;
let tmp_hk_roll_prior_47: f32 = 2.0_f32*tmp_hk_roll_prior_18*tmp_hk_roll_prior_45;
let tmp_hk_roll_prior_48: f32 = tmp_hk_roll_prior_29*tmp_hk_roll_prior_38;
let tmp_hk_roll_prior_49: f32 = tmp_hk_roll_prior_42*tmp_hk_roll_prior_43;
let tmp_hk_roll_prior_50: f32 = P[15][16]*tmp_hk_roll_prior_44 + P[16][16]*tmp_hk_roll_prior_46 + P[16][17]*tmp_hk_roll_prior_47 + P[6][16]*tmp_hk_roll_prior_48 + P[7][16]*tmp_hk_roll_prior_49;
let tmp_hk_roll_prior_51: f32 = P[15][17]*tmp_hk_roll_prior_44 + P[16][17]*tmp_hk_roll_prior_46 + P[17][17]*tmp_hk_roll_prior_47 + P[6][17]*tmp_hk_roll_prior_48 + P[7][17]*tmp_hk_roll_prior_49;
let tmp_hk_roll_prior_52: f32 = P[15][15]*tmp_hk_roll_prior_44 + P[15][16]*tmp_hk_roll_prior_46 + P[15][17]*tmp_hk_roll_prior_47 + P[6][15]*tmp_hk_roll_prior_48 + P[7][15]*tmp_hk_roll_prior_49;
let tmp_hk_roll_prior_53: f32 = P[6][15]*tmp_hk_roll_prior_44 + P[6][16]*tmp_hk_roll_prior_46 + P[6][17]*tmp_hk_roll_prior_47 + P[6][6]*tmp_hk_roll_prior_48 + P[6][7]*tmp_hk_roll_prior_49;
let tmp_hk_roll_prior_54: f32 = P[6][7]*tmp_hk_roll_prior_48 + P[7][15]*tmp_hk_roll_prior_44 + P[7][16]*tmp_hk_roll_prior_46 + P[7][17]*tmp_hk_roll_prior_47 + P[7][7]*tmp_hk_roll_prior_49;
let tmp_hk_roll_prior_55: f32 = R_CAR_ROLL + tmp_hk_roll_prior_44*tmp_hk_roll_prior_52 + tmp_hk_roll_prior_46*tmp_hk_roll_prior_50 + tmp_hk_roll_prior_47*tmp_hk_roll_prior_51 + tmp_hk_roll_prior_48*tmp_hk_roll_prior_53 + tmp_hk_roll_prior_49*tmp_hk_roll_prior_54;
let tmp_hk_roll_prior_56: f32 = 1.0_f32/tmp_hk_roll_prior_55;


// Observation Jacobians
H[6] = -tmp_hk_roll_prior_29*tmp_hk_roll_prior_38;
H[7] = -tmp_hk_roll_prior_42*tmp_hk_roll_prior_43;
H[15] = -tmp_hk_roll_prior_44;
H[16] = -tmp_hk_roll_prior_46;
H[17] = -tmp_hk_roll_prior_47;


// Kalman gains
K[0] = -tmp_hk_roll_prior_56*(P[0][15]*tmp_hk_roll_prior_44 + P[0][16]*tmp_hk_roll_prior_46 + P[0][17]*tmp_hk_roll_prior_47 + P[0][6]*tmp_hk_roll_prior_48 + P[0][7]*tmp_hk_roll_prior_49);
K[1] = -tmp_hk_roll_prior_56*(P[1][15]*tmp_hk_roll_prior_44 + P[1][16]*tmp_hk_roll_prior_46 + P[1][17]*tmp_hk_roll_prior_47 + P[1][6]*tmp_hk_roll_prior_48 + P[1][7]*tmp_hk_roll_prior_49);
K[2] = -tmp_hk_roll_prior_56*(P[2][15]*tmp_hk_roll_prior_44 + P[2][16]*tmp_hk_roll_prior_46 + P[2][17]*tmp_hk_roll_prior_47 + P[2][6]*tmp_hk_roll_prior_48 + P[2][7]*tmp_hk_roll_prior_49);
K[3] = -tmp_hk_roll_prior_56*(P[3][15]*tmp_hk_roll_prior_44 + P[3][16]*tmp_hk_roll_prior_46 + P[3][17]*tmp_hk_roll_prior_47 + P[3][6]*tmp_hk_roll_prior_48 + P[3][7]*tmp_hk_roll_prior_49);
K[4] = -tmp_hk_roll_prior_56*(P[4][15]*tmp_hk_roll_prior_44 + P[4][16]*tmp_hk_roll_prior_46 + P[4][17]*tmp_hk_roll_prior_47 + P[4][6]*tmp_hk_roll_prior_48 + P[4][7]*tmp_hk_roll_prior_49);
K[5] = -tmp_hk_roll_prior_56*(P[5][15]*tmp_hk_roll_prior_44 + P[5][16]*tmp_hk_roll_prior_46 + P[5][17]*tmp_hk_roll_prior_47 + P[5][6]*tmp_hk_roll_prior_48 + P[5][7]*tmp_hk_roll_prior_49);
K[6] = -tmp_hk_roll_prior_53*tmp_hk_roll_prior_56;
K[7] = -tmp_hk_roll_prior_54*tmp_hk_roll_prior_56;
K[8] = -tmp_hk_roll_prior_56*(P[6][8]*tmp_hk_roll_prior_48 + P[7][8]*tmp_hk_roll_prior_49 + P[8][15]*tmp_hk_roll_prior_44 + P[8][16]*tmp_hk_roll_prior_46 + P[8][17]*tmp_hk_roll_prior_47);
K[9] = -tmp_hk_roll_prior_56*(P[6][9]*tmp_hk_roll_prior_48 + P[7][9]*tmp_hk_roll_prior_49 + P[9][15]*tmp_hk_roll_prior_44 + P[9][16]*tmp_hk_roll_prior_46 + P[9][17]*tmp_hk_roll_prior_47);
K[10] = -tmp_hk_roll_prior_56*(P[10][15]*tmp_hk_roll_prior_44 + P[10][16]*tmp_hk_roll_prior_46 + P[10][17]*tmp_hk_roll_prior_47 + P[6][10]*tmp_hk_roll_prior_48 + P[7][10]*tmp_hk_roll_prior_49);
K[11] = -tmp_hk_roll_prior_56*(P[11][15]*tmp_hk_roll_prior_44 + P[11][16]*tmp_hk_roll_prior_46 + P[11][17]*tmp_hk_roll_prior_47 + P[6][11]*tmp_hk_roll_prior_48 + P[7][11]*tmp_hk_roll_prior_49);
K[12] = -tmp_hk_roll_prior_56*(P[12][15]*tmp_hk_roll_prior_44 + P[12][16]*tmp_hk_roll_prior_46 + P[12][17]*tmp_hk_roll_prior_47 + P[6][12]*tmp_hk_roll_prior_48 + P[7][12]*tmp_hk_roll_prior_49);
K[13] = -tmp_hk_roll_prior_56*(P[13][15]*tmp_hk_roll_prior_44 + P[13][16]*tmp_hk_roll_prior_46 + P[13][17]*tmp_hk_roll_prior_47 + P[6][13]*tmp_hk_roll_prior_48 + P[7][13]*tmp_hk_roll_prior_49);
K[14] = -tmp_hk_roll_prior_56*(P[14][15]*tmp_hk_roll_prior_44 + P[14][16]*tmp_hk_roll_prior_46 + P[14][17]*tmp_hk_roll_prior_47 + P[6][14]*tmp_hk_roll_prior_48 + P[7][14]*tmp_hk_roll_prior_49);
K[15] = -tmp_hk_roll_prior_52*tmp_hk_roll_prior_56;
K[16] = -tmp_hk_roll_prior_50*tmp_hk_roll_prior_56;
K[17] = -tmp_hk_roll_prior_51*tmp_hk_roll_prior_56;


// Innovation Variance
S = tmp_hk_roll_prior_55;
}
