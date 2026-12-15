#!/usr/bin/env python3
"""Exact symbolic checks for a proposed, unimplemented angular-jerk model.

No process intensity is selected. T=q_j=1 in positivity checks is only a
dimensionless covariance normalization, not an estimator configuration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sympy as sp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output path to preserve the exact-check receipt")
    T, tau, s, qj = sp.symbols("T tau s q_j", positive=True)
    labels = ["omega_end", "alpha_end", "omega_aperture_mean",
              "omega_interior", "alpha_interior", "theta_interior_integral"]
    kernels = [T-s, sp.Integer(1), (T-s)**2/(2*T),
               tau-s, sp.Integer(1), (tau-s)**2/2]
    covariance = sp.Matrix(6, 6, lambda i, j: sp.factor(qj*sp.integrate(
        kernels[i]*kernels[j], (s, 0, tau if max(i, j) >= 3 else T))))
    proposed = qj*sp.Matrix([
        [T**3/3, T**2/2, T**3/8],
        [T**2/2, T, T**2/6],
        [T**3/8, T**2/6, T**3/20],
    ])
    assert sp.simplify(covariance[:3, :3]-proposed) == sp.zeros(3)
    mean_map = sp.Matrix([[1, T], [0, 1], [1, T/2],
                         [1, tau], [0, 1], [tau, tau**2/2]])
    # A shared three-normal factor, ordered [omega_end,alpha_end,mean].
    scale = sp.diag(T**sp.Rational(3, 2), sp.sqrt(T), T**sp.Rational(3, 2))
    coefficients = sp.Matrix([
        [sp.Rational(1, 2), 1/sp.sqrt(12), 0],
        [1, 0, 0],
        [sp.Rational(1, 6), 1/sp.sqrt(48), 1/sp.sqrt(720)],
    ])
    factor = sp.sqrt(qj)*scale*coefficients
    assert sp.simplify(factor*factor.T-proposed) == sp.zeros(3)
    principal_minors = [sp.factor(proposed[:k, :k].det()) for k in range(1, 4)]
    assert principal_minors == [qj*T**3/3, qj**2*T**4/12, qj**3*T**7/8640]
    # Initial state is conditioned on in these process-bridge identities.
    mean_bridge_coefficients = sp.simplify(proposed[2, :2]*proposed[:2, :2].inv())
    mean_bridge_variance = sp.factor(proposed[2, 2]-
        (mean_bridge_coefficients*proposed[:2, 2])[0])
    assert mean_bridge_coefficients == sp.Matrix([[sp.Rational(1, 2), -T/12]])
    assert mean_bridge_variance == qj*T**3/720
    interior_coefficients = (covariance[3, :3]*proposed.inv()).applyfunc(sp.factor)
    interior_variance = sp.factor(covariance[3, 3]-
                                 (interior_coefficients*covariance[:3, 3])[0])
    expected_interior = qj*tau**3*(T-tau)**3*(4*T**2-15*T*tau+15*tau**2)/(12*T**5)
    assert sp.simplify(interior_variance-expected_interior) == 0
    assert covariance.subs(tau, 0)[3:, :] == sp.zeros(3, 6)
    at_end = covariance.subs(tau, T)
    assert at_end[3, :] == at_end[0, :]
    assert at_end[4, :] == at_end[1, :]
    assert at_end[5, :] == T*at_end[2, :]
    positivity = {}
    for fraction in [sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(3, 4)]:
        normalized = covariance.subs({T: 1, tau: fraction, qj: 1})
        minors = [normalized[:k, :k].det() for k in range(1, 7)]
        assert all(m > 0 for m in minors)
        positivity[str(fraction)] = list(map(str, minors))
    encode = lambda matrix: [[str(sp.factor(x)) for x in row] for row in matrix.tolist()]
    result = {
        "status": "Proposed/unimplemented; exact symbolic linear-functional identities",
        "scope": "Per axis, d omega=alpha dt, d alpha=sqrt(q_j) dW; constant bias only",
        "assumptions": ["T>0", "0<=tau<=T", "q_j>0 for positive definiteness",
                        "Initial state independent of future jerk and gyro white noise"],
        "q_j_units": "rad^2/s^5", "chosen_q_j": None,
        "labels": labels,
        "kernels": [{"label": label, "kernel_without_sqrt_q": str(kernel),
                     "support": "0<=s<=T" if i < 3 else "0<=s<=tau"}
                    for i, (label, kernel) in enumerate(zip(labels, kernels))],
        "mean_map_columns": ["omega_initial", "alpha_initial"],
        "mean_map": encode(mean_map),
        "joint_process_covariance": encode(covariance),
        "three_functional_covariance_latex": sp.latex(proposed),
        "three_functional_shared_normal_factor": encode(factor),
        "three_functional_principal_minors": list(map(str, principal_minors)),
        "mean_given_initial_and_endpoints_coefficients": encode(mean_bridge_coefficients),
        "mean_given_initial_and_endpoints_variance": str(mean_bridge_variance),
        "interior_rate_given_initial_and_three_functionals_coefficients": encode(interior_coefficients),
        "interior_rate_conditional_variance": str(sp.factor(expected_interior)),
        "interior_positive_definiteness_exact_normalized_checks": positivity,
        "gyro_sensor_noise": "Additional independent Q_g/T only in the raw aperture-mean observation",
        "checked": ["Proposed covariance by kernel integration", "Exact shared factor",
                    "Positive principal minors", "Mean bridge",
                    "Interior rate bridge", "tau=0 and tau=T identities"],
        "rotation_warning": "theta is a vector integral, not an exact SO(3) rotation vector",
        "sympy_version": sp.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(args.output)
    print("All exact symbolic checks passed; no q_j selected.")


if __name__ == "__main__":
    main()
