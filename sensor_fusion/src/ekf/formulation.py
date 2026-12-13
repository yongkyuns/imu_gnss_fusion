"""Authoritative symbolic model for the 18-error-state local-NED EKF.

Regenerate Rust fragments with:
    python sensor_fusion/src/ekf/formulation.py --emit-rust

OAN conventions: C_ab maps b coordinates into a coordinates; quaternions are
scalar-first Hamilton rotations. n is local NED, s is the IMU sensor, and c is
the forward/right/down car frame. q_ns propagates sensor attitude; q_cs is the
constant sensor-to-car mount. Both attitude errors multiply on the left, in
navigation and car axes respectively. All additive errors are true minus
nominal. b_f and b_w are sensor corrections ADDED to measured inputs.

Nominal order: p_n[3], v_n[3], q_ns[4], b_f[3], b_w[3], q_cs[4].
Error order:   dp_n[3], dv_n[3], psi_n[3], db_f[3], db_w[3], psi_c[3].
Noise order:   accel_delta_s[3], gyro_delta_s[3], b_f_rw[3], b_w_rw[3], mount_rw_c[3].

The existing first-order local-NED mechanization and physical noise model are
retained. The Rust wrapper normalizes q_ns after prediction. The exact local derivative
of that normalized small-angle quaternion increment is included in F/G. Scalar observations use z-h(nominal) and generated H, K and S.
"""

import sys
from pathlib import Path

from sympy import Matrix, Symbol, atan2, cse, simplify, sqrt, symbols


SCRIPT_DIR = Path(__file__).resolve().parent
CRATE_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(CRATE_DIR))

from code_gen import RustCodeGenerator


GENERATED_RUST_DIR = SCRIPT_DIR / "generated"


def create_symmetric_cov_matrix(n):
    """Create symbolic covariance matrix with one symbol per upper-triangle cell.

    The generated scalar-update expressions use this matrix to derive `H`,
    `K = P H^T / S`, and `S = H P H^T + R`. Lower-triangle entries alias the
    same upper-triangle symbols so the symbolic covariance is exactly symmetric.
    """

    def create_cov(i, j):
        if j >= i:
            return Symbol(f"P[{i}][{j}]", real=True)
        return 0

    p = Matrix(n, n, create_cov)
    for i in range(n):
        for j in range(n):
            if i > j:
                p[i, j] = p[j, i]
    return p


def generate_observation_equations(p_cov, state, observation, variance, varname, linearization_subs=None):
    """Derive one scalar EKF observation update.

    Args:
        p_cov: Symbolic covariance matrix for the EKF error state.
        state: EKF error-state vector.
        observation: Predicted scalar measurement expressed in terms of the
            perturbed/true state.
        variance: Measurement variance symbol emitted into generated Rust.
        varname: Prefix for common-subexpression temporaries.
        linearization_subs: Optional substitutions, usually zero-error
            substitutions, applied after differentiating.

    Returns:
        SymPy CSE tuple for `[H, K, S]`, where `H` is row-vector Jacobian, `K` is
        the covariance-weighted scalar gain, and `S` is innovation variance.
    """

    h = Matrix([observation]).jacobian(state)
    if linearization_subs is not None:
        h = h.subs(linearization_subs)
    innov_var = h * p_cov * h.T + Matrix([variance])
    k = p_cov * h.T / innov_var[0, 0]
    expr = cse(Matrix.vstack(h.transpose(), k, Matrix([innov_var[0, 0]])),
               symbols(f"{varname}0:1000"),
               optimizations="basic")
    return expr


def write_observation_equations(path, equations, state_dim):
    """Emit generated Rust assignments for a scalar observation update."""

    gen = RustCodeGenerator(str(path))
    gen.print_string("Sub Expressions")
    gen.write_subexpressions(equations[0])
    values = equations[1]
    if len(values) == 1 and isinstance(values[0], Matrix):
        values = values[0]
    gen.print_string("Observation Jacobians")
    gen.write_matrix(Matrix(values[0:state_dim]), "H")
    gen.print_string("Kalman gains")
    gen.write_matrix(Matrix(values[state_dim:2 * state_dim]), "K")
    gen.print_string("Innovation Variance")
    gen.file.write(f"S = {gen.get_ccode(values[2 * state_dim])};\n")
    gen.close()


def quat_to_rot(q):
    """Return active DCM `C_ab = R(q_ab)` for quaternion `[w, x, y, z]`."""

    q0, q1, q2, q3 = q
    return Matrix(
        [
            [
                1 - 2 * q2**2 - 2 * q3**2,
                2 * (q1 * q2 - q0 * q3),
                2 * (q1 * q3 + q0 * q2),
            ],
            [
                2 * (q1 * q2 + q0 * q3),
                1 - 2 * q1**2 - 2 * q3**2,
                2 * (q2 * q3 - q0 * q1),
            ],
            [
                2 * (q1 * q3 - q0 * q2),
                2 * (q2 * q3 + q0 * q1),
                1 - 2 * q1**2 - 2 * q2**2,
            ],
        ]
    )


def quat_mult(p, q):
    """Hamilton product with active-composition convention."""

    return Matrix(
        [
            p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
            p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
            p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
            p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
        ]
    )


def quat_conj(q):
    """Quaternion conjugate; inverse for unit quaternions."""

    return Matrix([q[0], -q[1], -q[2], -q[3]])


def delta_quat(psi):
    """First-order small-angle quaternion `[1, 0.5*psi]`."""

    return Matrix([1, 0.5 * psi[0], 0.5 * psi[1], 0.5 * psi[2]])


def skew(v):
    """Skew matrix satisfying `skew(a) b = a x b`."""

    return Matrix([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def normalized_delta_quat(angle):
    """The runtime's normalized first-order quaternion increment."""

    q = delta_quat(angle)
    return q / sqrt(q.dot(q))


def build_symbolic_model():
    """Build the nominal graph and native OAN local error coordinates."""

    dt = Symbol("dt", real=True)
    g = Symbol("g", real=True)
    p_n = Matrix(symbols("pn pe pd", real=True))
    v_n = Matrix(symbols("vn ve vd", real=True))
    q_ns = Matrix(symbols("q_ns0 q_ns1 q_ns2 q_ns3", real=True))
    b_f = Matrix(symbols("b_fx b_fy b_fz", real=True))
    b_w = Matrix(symbols("b_wx b_wy b_wz", real=True))
    q_cs = Matrix(symbols("q_cs0 q_cs1 q_cs2 q_cs3", real=True))
    dp_n = Matrix(symbols("dp_n dp_e dp_d", real=True))
    dv_n = Matrix(symbols("dv_n dv_e dv_d", real=True))
    psi_n = Matrix(symbols("psi_nx psi_ny psi_nz", real=True))
    db_f = Matrix(symbols("db_fx db_fy db_fz", real=True))
    db_w = Matrix(symbols("db_wx db_wy db_wz", real=True))
    psi_c = Matrix(symbols("psi_cx psi_cy psi_cz", real=True))
    d_ang = Matrix(symbols("dax day daz", real=True))
    d_vel = Matrix(symbols("dvx dvy dvz", real=True))
    c_ns = quat_to_rot(q_ns)
    c_cs = quat_to_rot(q_cs)
    delta_angle = d_ang + b_w * dt
    delta_velocity = d_vel + b_f * dt
    q_ns_new = quat_mult(q_ns, delta_quat(delta_angle))
    v_n_new = v_n + c_ns * delta_velocity + Matrix([0, 0, g]) * dt
    p_n_new = p_n + v_n * dt
    x_nom = Matrix.vstack(p_n, v_n, q_ns, b_f, b_w, q_cs)
    x_nom_new = Matrix.vstack(p_n_new, v_n_new, q_ns_new, b_f, b_w, q_cs)
    dx = Matrix.vstack(dp_n, dv_n, psi_n, db_f, db_w, psi_c)
    return dict(
        dt=dt, p_n=p_n, v_n=v_n, q_ns=q_ns, b_f=b_f, b_w=b_w,
        q_cs=q_cs, dp_n=dp_n, dv_n=dv_n, psi_n=psi_n, db_f=db_f,
        db_w=db_w, psi_c=psi_c, d_ang=d_ang, d_vel=d_vel, c_ns=c_ns,
        c_cs=c_cs, delta_angle=delta_angle, delta_velocity=delta_velocity,
        x_nom=x_nom, x_nom_new=x_nom_new, dx=dx,
        state_dim_nominal=x_nom.rows, state_dim_error=dx.rows,
        attitude_reset_jacobian=Matrix.eye(3) + skew(psi_n) / 2,
    )


def derive_error_dynamics():
    """Differentiate the discrete local errors in their resolved frames.

    A common right sensor increment cancels from the navigation-frame left
    attitude error. A perturbed sensor increment contributes the relative
    rotation dq(angle + perturbation) * dq(angle)^*. Differentiate that exact
    normalized increment before transporting it with C_ns. Translation is the
    first-order expansion of (I + [psi_n x]) C_ns (d_vel + b_f dt).
    """

    model = build_symbolic_model()
    dt = model["dt"]
    n_dvel = Matrix(symbols("n_dvx n_dvy n_dvz", real=True))
    n_dang = Matrix(symbols("n_dax n_day n_daz", real=True))
    n_b_f = Matrix(symbols("n_b_fx n_b_fy n_b_fz", real=True))
    n_b_w = Matrix(symbols("n_b_wx n_b_wy n_b_wz", real=True))
    n_mount = Matrix(symbols("n_mount_x n_mount_y n_mount_z", real=True))
    w = Matrix.vstack(n_dvel, n_dang, n_b_f, n_b_w, n_mount)
    angle = Matrix(symbols("angle_x angle_y angle_z", real=True))
    perturbation = Matrix(symbols("eps_x eps_y eps_z", real=True))
    relative = quat_mult(
        normalized_delta_quat(angle + perturbation),
        quat_conj(normalized_delta_quat(angle)),
    )
    increment_jacobian = (2 * relative[1:4, 0]).jacobian(perturbation)
    increment_jacobian = increment_jacobian.subs({x: 0 for x in perturbation}).applyfunc(simplify)
    increment_jacobian = increment_jacobian.subs(dict(zip(angle, model["delta_angle"])))
    c_ns = model["c_ns"]
    dp_next = model["dp_n"] + model["dv_n"] * dt
    dv_next = (
        model["dv_n"] - skew(c_ns * model["delta_velocity"]) * model["psi_n"]
        + c_ns * (model["db_f"] * dt + n_dvel)
    )
    psi_n_next = model["psi_n"] + c_ns * increment_jacobian * (model["db_w"] * dt + n_dang)
    dx_next = Matrix.vstack(
        dp_next, dv_next, psi_n_next,
        model["db_f"] + n_b_f * dt,
        model["db_w"] + n_b_w * dt,
        model["psi_c"] + n_mount,
    )
    return {**model, "w": w, "dx_next": dx_next,
            "F": dx_next.jacobian(model["dx"]), "G": dx_next.jacobian(w)}


def derive_measurement_model():
    """Derive GNSS, car velocity/NHC, and car-roll scalar rows.

    C_ns_true=(I+[psi_n x]) C_ns and C_cs_true=(I+[psi_c x]) C_cs.
    The car velocity is C_cs_true C_ns_true^T (v_n+dv_n), so mount
    sensitivity is explicit. Car roll is derived from C_nc=C_ns C_cs^T.
    """

    model = build_symbolic_model()
    p_cov = create_symmetric_cov_matrix(model["state_dim_error"])
    zero = {symbol: 0 for symbol in model["dx"]}
    c_ns_true = (Matrix.eye(3) + skew(model["psi_n"])) * model["c_ns"]
    c_cs_true = (Matrix.eye(3) + skew(model["psi_c"])) * model["c_cs"]
    v_true = model["v_n"] + model["dv_n"]
    p_true = model["p_n"] + model["dp_n"]
    v_car = c_cs_true * c_ns_true.T * v_true
    c_nc_true = c_ns_true * c_cs_true.T
    car_roll = atan2(c_nc_true[2, 1], c_nc_true[2, 2])
    observations = {}
    for axis, component in enumerate("ned"):
        for name, value, variance in [
            (f"gps_pos_{component}", p_true[axis], f"R_POS_{component.upper()}"),
            (f"gps_vel_{component}", v_true[axis], f"R_VEL_{component.upper()}"),
        ]:
            observations[name] = generate_observation_equations(
                p_cov, model["dx"], value, Symbol(variance, real=True), f"tmp_hk_{name}_", zero)
    for axis, component in enumerate("xyz"):
        name = f"car_vel_{component}"
        observations[name] = generate_observation_equations(
            p_cov, model["dx"], v_car[axis], Symbol("R_CAR_VEL", real=True), f"tmp_hk_{name}_", zero)
    observations["car_roll_prior"] = generate_observation_equations(
        p_cov, model["dx"], car_roll, Symbol("R_CAR_ROLL", real=True), "tmp_hk_roll_prior_", zero)
    return {**model, "P_cov": p_cov, **observations}


def emit_cse_matrix_assignments(path, title, matrix, variable_name, symbol_prefix, is_symmetric=False):
    """Emit CSE-optimized Rust assignments for a matrix."""

    expr = cse(matrix, symbols(f"{symbol_prefix}0:4000"), optimizations="basic")
    gen = RustCodeGenerator(str(path))
    gen.print_string(title)
    gen.write_subexpressions(expr[0])
    values = expr[1]
    if len(values) == 1 and isinstance(values[0], Matrix):
        values = values[0]
    gen.write_matrix(Matrix(values), variable_name, is_symmetric)
    gen.close()


def emit_matrix_supports(path, matrices):
    """Emit sparse row-support metadata for generated covariance propagation."""

    with open(path, "w") as file:
        file.write("// Generated EKF transition sparsity supports\n")
        for prefix, matrix, rows in matrices:
            supports = []
            max_len = 0
            for i in range(matrix.shape[0]):
                row_support = [j for j in range(matrix.shape[1]) if matrix[i, j] != 0]
                supports.append(row_support)
                max_len = max(max_len, len(row_support))
            file.write(f"pub const {prefix}_MAX_ROW_NONZERO: usize = {max_len};\n")
            file.write(f"pub const {prefix}_ROW_COUNTS: [usize; {rows}] = [\n")
            file.write("    " + ", ".join(str(len(row)) for row in supports) + ",\n")
            file.write("];\n")
            file.write(
                f"pub const {prefix}_ROW_COLS: [[usize; {prefix}_MAX_ROW_NONZERO]; {rows}] = [\n"
            )
            for row in supports:
                padded = row + [0] * (max_len - len(row))
                file.write("    [" + ", ".join(str(col) for col in padded) + "],\n")
            file.write("];\n\n")


def emit_nominal_prediction_rust(model):
    """Emit the EKF nominal prediction snippet.

    Only attitude, velocity, and position assignments are generated here because
    bias and mount nominal states are unchanged by propagation.
    """

    q_new = model["x_nom_new"][6:10, 0]
    v_new = model["x_nom_new"][3:6, 0]
    p_new = model["x_nom_new"][0:3, 0]
    state_new = Matrix.vstack(q_new, v_new, p_new)
    expr = cse(state_new, symbols("tmp_pred0:2000"), optimizations="basic")
    pred_path = GENERATED_RUST_DIR / "nominal_prediction_generated.rs"
    gen = RustCodeGenerator(str(pred_path))
    gen.print_string("Generated EKF nominal-state prediction")
    gen.write_subexpressions(expr[0])

    values = expr[1]
    if len(values) == 1 and isinstance(values[0], Matrix):
        values = values[0]

    state_names = ["q_ns0", "q_ns1", "q_ns2", "q_ns3", "vn", "ve", "vd", "pn", "pe", "pd"]
    write_string = ""
    for i, name in enumerate(state_names):
        write_string += f"nominal.{name} = {gen.get_ccode(values[i])};\n"
    gen.file.write(write_string)
    gen.close()


def emit_generated_rust():
    """Regenerate all EKF Rust fragments from the symbolic model."""

    model = derive_error_dynamics()
    meas = derive_measurement_model()
    GENERATED_RUST_DIR.mkdir(parents=True, exist_ok=True)

    pred_path = GENERATED_RUST_DIR / "nominal_prediction_generated.rs"
    f_path = GENERATED_RUST_DIR / "error_transition_generated.rs"
    g_path = GENERATED_RUST_DIR / "error_noise_input_generated.rs"
    support_path = GENERATED_RUST_DIR / "error_transition_support_generated.rs"
    reset_path = GENERATED_RUST_DIR / "attitude_reset_jacobian_generated.rs"
    gps_pos_n_path = GENERATED_RUST_DIR / "gps_pos_n_generated.rs"
    gps_pos_e_path = GENERATED_RUST_DIR / "gps_pos_e_generated.rs"
    gps_pos_d_path = GENERATED_RUST_DIR / "gps_pos_d_generated.rs"
    gps_vel_n_path = GENERATED_RUST_DIR / "gps_vel_n_generated.rs"
    gps_vel_e_path = GENERATED_RUST_DIR / "gps_vel_e_generated.rs"
    gps_vel_d_path = GENERATED_RUST_DIR / "gps_vel_d_generated.rs"
    car_vel_x_path = GENERATED_RUST_DIR / "car_vel_x_generated.rs"
    car_vel_y_path = GENERATED_RUST_DIR / "car_vel_y_generated.rs"
    car_vel_z_path = GENERATED_RUST_DIR / "car_vel_z_generated.rs"
    car_roll_prior_path = GENERATED_RUST_DIR / "car_roll_prior_generated.rs"

    emit_nominal_prediction_rust(model)
    emit_cse_matrix_assignments(
        f_path,
        "Generated EKF error-state transition matrix",
        model["F"],
        "F",
        "tmp_f",
    )
    emit_cse_matrix_assignments(
        g_path,
        "Generated EKF error-state noise input matrix",
        model["G"],
        "G",
        "tmp_g",
    )
    emit_matrix_supports(
        support_path,
        [
            ("F", model["F"], "ERROR_STATES"),
            ("G", model["G"], "ERROR_STATES"),
        ],
    )
    emit_cse_matrix_assignments(
        reset_path,
        "Generated first-order EKF attitude reset Jacobian block",
        model["attitude_reset_jacobian"],
        "G_reset_psi",
        "tmp_reset",
    )
    state_dim = model["state_dim_error"]
    write_observation_equations(gps_pos_n_path, meas["gps_pos_n"], state_dim)
    write_observation_equations(gps_pos_e_path, meas["gps_pos_e"], state_dim)
    write_observation_equations(gps_pos_d_path, meas["gps_pos_d"], state_dim)
    write_observation_equations(gps_vel_n_path, meas["gps_vel_n"], state_dim)
    write_observation_equations(gps_vel_e_path, meas["gps_vel_e"], state_dim)
    write_observation_equations(gps_vel_d_path, meas["gps_vel_d"], state_dim)
    write_observation_equations(car_vel_x_path, meas["car_vel_x"], state_dim)
    write_observation_equations(car_vel_y_path, meas["car_vel_y"], state_dim)
    write_observation_equations(car_vel_z_path, meas["car_vel_z"], state_dim)
    write_observation_equations(car_roll_prior_path, meas["car_roll_prior"], state_dim)

    for path in [
        pred_path,
        f_path,
        g_path,
        reset_path,
        gps_pos_n_path,
        gps_pos_e_path,
        gps_pos_d_path,
        gps_vel_n_path,
        gps_vel_e_path,
        gps_vel_d_path,
        car_vel_x_path,
        car_vel_y_path,
        car_vel_z_path,
        car_roll_prior_path,
    ]:
        print("Wrote:", path)


if __name__ == "__main__":
    if "--emit-rust" in sys.argv:
        emit_generated_rust()
    elif "--derive-fg" in sys.argv:
        model = derive_error_dynamics()
        print("F shape:", model["F"].shape)
        print("G shape:", model["G"].shape)
    else:
        model = build_symbolic_model()
        print("EKF nominal dimension:", model["state_dim_nominal"])
        print("EKF error dimension:", model["state_dim_error"])
