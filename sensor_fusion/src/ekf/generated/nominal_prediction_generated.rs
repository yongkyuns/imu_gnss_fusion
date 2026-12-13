{
// Generated EKF nominal-state prediction
let tmp_pred0: f32 = 0.5_f32*b_wx*dt + 0.5_f32*dax;
let tmp_pred1: f32 = b_wy*dt + day;
let tmp_pred2: f32 = 0.5_f32*q_ns2;
let tmp_pred3: f32 = b_wz*dt + daz;
let tmp_pred4: f32 = 0.5_f32*q_ns3;
let tmp_pred5: f32 = 0.5_f32*q_ns0;
let tmp_pred6: f32 = 0.5_f32*q_ns1;
let tmp_pred7: f32 = q_ns0*q_ns2;
let tmp_pred8: f32 = q_ns1*q_ns3;
let tmp_pred9: f32 = b_fz*dt + dvz;
let tmp_pred10: f32 = 2.0_f32*tmp_pred9;
let tmp_pred11: f32 = q_ns0*q_ns3;
let tmp_pred12: f32 = q_ns1*q_ns2;
let tmp_pred13: f32 = b_fy*dt + dvy;
let tmp_pred14: f32 = 2.0_f32*tmp_pred13;
let tmp_pred15: f32 = b_fx*dt + dvx;
let tmp_pred16: f32 = 2.0_f32*q_ns2*q_ns2;
let tmp_pred17: f32 = 2.0_f32*q_ns3*q_ns3 - 1.0_f32;
let tmp_pred18: f32 = 2.0_f32*tmp_pred15;
let tmp_pred19: f32 = q_ns0*q_ns1;
let tmp_pred20: f32 = q_ns2*q_ns3;
let tmp_pred21: f32 = 2.0_f32*q_ns1*q_ns1;


nominal.q_ns0 = q_ns0 - q_ns1*tmp_pred0 - tmp_pred1*tmp_pred2 - tmp_pred3*tmp_pred4;
nominal.q_ns1 = q_ns0*tmp_pred0 + q_ns1 - tmp_pred1*tmp_pred4 + tmp_pred2*tmp_pred3;
nominal.q_ns2 = q_ns2 + q_ns3*tmp_pred0 + tmp_pred1*tmp_pred5 - tmp_pred3*tmp_pred6;
nominal.q_ns3 = -q_ns2*tmp_pred0 + q_ns3 + tmp_pred1*tmp_pred6 + tmp_pred3*tmp_pred5;
nominal.vn = tmp_pred10*(tmp_pred7 + tmp_pred8) - tmp_pred14*(tmp_pred11 - tmp_pred12) - tmp_pred15*(tmp_pred16 + tmp_pred17) + vn;
nominal.ve = -tmp_pred10*(tmp_pred19 - tmp_pred20) - tmp_pred13*(tmp_pred17 + tmp_pred21) + tmp_pred18*(tmp_pred11 + tmp_pred12) + ve;
nominal.vd = dt*g + tmp_pred14*(tmp_pred19 + tmp_pred20) - tmp_pred18*(tmp_pred7 - tmp_pred8) - tmp_pred9*(tmp_pred16 + tmp_pred21 - 1.0_f32) + vd;
nominal.pn = dt*vn + pn;
nominal.pe = dt*ve + pe;
nominal.pd = dt*vd + pd;
}
