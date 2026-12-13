{
// Generated EKF error-state noise input matrix
let tmp_g0: f32 = 2.0_f32*q_ns2*q_ns2;
let tmp_g1: f32 = 2.0_f32*q_ns3*q_ns3 - 1.0_f32;
let tmp_g2: f32 = tmp_g0 + tmp_g1;
let tmp_g3: f32 = q_ns0*q_ns3;
let tmp_g4: f32 = -q_ns1*q_ns2 + tmp_g3;
let tmp_g5: f32 = q_ns0*q_ns2;
let tmp_g6: f32 = q_ns1*q_ns3;
let tmp_g7: f32 = tmp_g5 + tmp_g6;
let tmp_g8: f32 = q_ns1*q_ns2;
let tmp_g9: f32 = tmp_g3 + tmp_g8;
let tmp_g10: f32 = 2.0_f32*q_ns1*q_ns1;
let tmp_g11: f32 = tmp_g1 + tmp_g10;
let tmp_g12: f32 = q_ns0*q_ns1;
let tmp_g13: f32 = -q_ns2*q_ns3 + tmp_g12;
let tmp_g14: f32 = -q_ns1*q_ns3 + tmp_g5;
let tmp_g15: f32 = q_ns2*q_ns3;
let tmp_g16: f32 = tmp_g12 + tmp_g15;
let tmp_g17: f32 = tmp_g0 + tmp_g10 - 1.0_f32;
let tmp_g18: f32 = b_wy*dt + day;
let tmp_g19: f32 = b_wz*dt + daz;
let tmp_g20: f32 = b_wx*dt + dax;
let tmp_g21: f32 = 1.0_f32/(0.25_f32*tmp_g18*tmp_g18 + 0.25_f32*tmp_g19*tmp_g19 + 0.25_f32*tmp_g20*tmp_g20 + 1.0_f32);
let tmp_g22: f32 = 1.0_f32*tmp_g21;
let tmp_g23: f32 = 2.0_f32*tmp_g3;
let tmp_g24: f32 = 2.0_f32*tmp_g8;
let tmp_g25: f32 = 1.0_f32*tmp_g20;
let tmp_g26: f32 = 0.5_f32*tmp_g2;
let tmp_g27: f32 = 2.0_f32*tmp_g5;
let tmp_g28: f32 = 2.0_f32*tmp_g6;
let tmp_g29: f32 = 1.0_f32*tmp_g18;
let tmp_g30: f32 = 0.5_f32*tmp_g11;
let tmp_g31: f32 = 2.0_f32*tmp_g12;
let tmp_g32: f32 = 2.0_f32*tmp_g15;
let tmp_g33: f32 = 1.0_f32*tmp_g19;
let tmp_g34: f32 = 0.5_f32*tmp_g17;


G[3][0] = -tmp_g2;
G[4][0] = 2.0_f32*tmp_g9;
G[5][0] = -2.0_f32*tmp_g14;
G[3][1] = -2.0_f32*tmp_g4;
G[4][1] = -tmp_g11;
G[5][1] = 2.0_f32*tmp_g16;
G[3][2] = 2.0_f32*tmp_g7;
G[4][2] = -2.0_f32*tmp_g13;
G[5][2] = -tmp_g17;
G[6][3] = -tmp_g22*(tmp_g18*tmp_g7 + tmp_g19*tmp_g4 + tmp_g2);
G[7][3] = tmp_g21*(tmp_g13*tmp_g29 - tmp_g19*tmp_g30 + tmp_g23 + tmp_g24);
G[8][3] = tmp_g21*(tmp_g16*tmp_g33 + tmp_g18*tmp_g34 - tmp_g27 + tmp_g28);
G[6][4] = tmp_g21*(tmp_g19*tmp_g26 - tmp_g23 + tmp_g24 + tmp_g25*tmp_g7);
G[7][4] = -tmp_g22*(tmp_g11 + tmp_g13*tmp_g20 + tmp_g19*tmp_g9);
G[8][4] = tmp_g21*(tmp_g14*tmp_g33 - tmp_g20*tmp_g34 + tmp_g31 + tmp_g32);
G[6][5] = tmp_g21*(-tmp_g18*tmp_g26 + tmp_g25*tmp_g4 + tmp_g27 + tmp_g28);
G[7][5] = tmp_g21*(tmp_g20*tmp_g30 + tmp_g29*tmp_g9 - tmp_g31 + tmp_g32);
G[8][5] = -tmp_g22*(tmp_g14*tmp_g18 + tmp_g16*tmp_g20 + tmp_g17);
G[9][6] = dt;
G[10][7] = dt;
G[11][8] = dt;
G[12][9] = dt;
G[13][10] = dt;
G[14][11] = dt;
G[15][12] = 1.0_f32;
G[16][13] = 1.0_f32;
G[17][14] = 1.0_f32;


}
