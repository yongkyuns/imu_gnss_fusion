#!/usr/bin/env python3
"""Independent exact linear rate/acceleration reference and frozen stresses.

Known constant bias is removed. This is not a nonlinear navigation oracle.
The matched Gaussian population checks conditioning; deterministic cases test
motion-prior mismatch. No height data or fitted trajectory parameters are used.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
from scipy.stats import chi2, norm, t as student_t


def segment(dt, q):
    """State [rate,alpha,integral], with a continuing (not reset) integral."""
    f = np.array([[1., dt, 0.], [0., 1., 0.], [dt, dt*dt/2, 1.]])
    covariance = q*np.array([
        [dt**3/3, dt**2/2, dt**4/8],
        [dt**2/2, dt, dt**3/6],
        [dt**4/8, dt**3/6, dt**5/20]])
    return f, covariance


def window(dt, q, prior, gyro_intensity):
    """Exact endpoint/gyro-average joint Gaussian, including process cross."""
    f, full = segment(dt, q)
    transition, h = f[:2, :2], np.array([1., dt/2])
    p = transition @ prior @ transition.T+full[:2, :2]
    cross = transition @ prior @ h+full[:2, 2]/dt
    innovation = float(h @ prior @ h+full[2, 2]/dt**2+gyro_intensity/dt)
    return transition, h, cross/innovation, p-np.outer(cross, cross)/innovation, innovation


def jerk_draw_factor(dt, q):
    """Shared noise for [rate_end,alpha_end,mean_rate], three normals."""
    return math.sqrt(q)*np.diag([dt**1.5, dt**.5, dt**1.5]) @ np.array([
        [.5, 1/math.sqrt(12), 0.],
        [1., 0., 0.],
        [1/6, 1/math.sqrt(48), 1/math.sqrt(720)]])


def fixed_motion(time, case):
    """Rate, acceleration and an antiderivative of rate; independent stresses."""
    t = np.asarray(time)
    if case == "quiet":
        return np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)
    if case == "constant_acceleration":
        return .05*t, np.full_like(t, .05), .025*t*t
    if case == "smooth_reversal":
        x = np.stack(((t-10)/2, (t-30)/2, (t-50)/2), axis=-1)
        weights = np.array([1., -2., 1.])
        tanh = np.tanh(x)
        return (.15*(tanh @ weights),
                .075*((1-tanh*tanh) @ weights),
                .3*((np.logaddexp(x, -x)-math.log(2)) @ weights))
    if case == "harmonic":
        return (.12*np.sin(.7*t)+.03*np.sin(3*t+.4),
                .084*np.cos(.7*t)+.09*np.cos(3*t+.4),
                -.12/.7*np.cos(.7*t)-.01*np.cos(3*t+.4))
    raise ValueError(case)


def ensemble_sources(seeds, steps, matched):
    """Independent streams per trial; repeat unchanged across model choices."""
    gyro = np.stack([np.random.default_rng(np.random.SeedSequence([s, 1])).normal(size=steps)
                     for s in seeds], axis=1)
    if not matched:
        return gyro, None, None
    initial = np.stack([np.random.default_rng(np.random.SeedSequence([s, 0])).normal(size=2)
                        for s in seeds])
    jerk = np.stack([np.random.default_rng(np.random.SeedSequence([s, 2])).normal(size=(steps, 3))
                     for s in seeds], axis=1)
    return gyro, initial, jerk


def interval(values):
    values = np.asarray(values)
    mean = float(values.mean())
    radius = float(student_t.ppf(.975, len(values)-1)*values.std(ddof=1)/math.sqrt(len(values)))
    return {"mean": mean, "interval95": [mean-radius, mean+radius]}


def coverage(errors, sigma):
    n = len(errors)
    covered = int(np.count_nonzero(np.abs(errors) <= norm.ppf(.975)*sigma))
    p, z = covered/n, float(norm.ppf(.975))
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    low, high = center-radius, center+radius
    return {"covered": covered, "n": n, "probability": p, "wilson95": [low, high],
            "engineering_assessment": ("pass" if .92 <= low and high <= .98 else
                "fail" if high < .92 or low > .98 else "inconclusive")}


def score(time, truth, mean, p, innovation=None):
    error = truth-mean
    whitened = np.linalg.solve(np.linalg.cholesky(p), error.T).T
    n = len(error)
    result = {"epoch_s": time, "n": n, "mean_error": error.mean(axis=0).tolist(),
              "rmse": np.sqrt(np.mean(error*error, axis=0)).tolist(),
              "centered_rms": error.std(axis=0).tolist(),
              "predicted_sigma": np.sqrt(np.diag(p)).tolist(),
              "covariance": p.tolist(), "mean_nees": float(np.mean(np.sum(whitened**2, axis=1))),
              "normalized_nees_gaussian_reference95": (chi2.ppf([.025,.975],2*n)/(2*n)).tolist(),
              "whitened_mean": whitened.mean(axis=0).tolist(),
              "whitened_second_moment": (whitened.T @ whitened/n).tolist(),
              "coverage95": [coverage(error[:, axis], math.sqrt(p[axis,axis])) for axis in range(2)],
              "mean_error_intervals": [interval(error[:, axis]) for axis in range(2)]}
    if innovation is not None:
        result["mean_nis"] = float(np.mean(innovation**2))
        result["nis_gaussian_reference95"] = (chi2.ppf([.025,.975],n)/n).tolist()
    return result, error

def run_case(protocol, kind, case, q, output):
    spec = protocol[kind]
    hz, n = protocol["imu_hz"], spec["runs"]
    dt, steps = 1/hz, round(spec["duration_s"]*hz)
    seeds = list(range(spec["first_seed"], spec["first_seed"]+n))
    matched = kind == "matched"
    gyro, initial, jerk = ensemble_sources(seeds, steps, matched)
    standard = np.array([protocol["initial_rate_sigma_rad_s"], protocol["initial_alpha_sigma_rad_s2"]])
    p, mean = np.diag(standard**2), np.zeros((n, 2))
    truth = initial*standard if matched else np.tile(np.array(fixed_motion(0., case)[:2]), (n,1))
    factor = jerk_draw_factor(dt, q)
    qg = protocol["gyro_intensity_rad2_s"]
    checkpoints = {round(t*hz): t for t in spec["checkpoints_s"]}
    first, first_error = score(0., truth, mean, p)
    saved, errors = [first], [first_error]
    lags = protocol["innovation_lags"]
    ring = np.zeros((max(lags)+1, n))
    products, product_count = np.zeros((len(lags), n)), np.zeros(len(lags), dtype=int)
    sums, squares = np.zeros(n), np.zeros(n)
    error_squares, sigma_squares, maximum_mean_error = np.zeros(2), np.zeros(2), np.zeros(2)
    for step in range(steps):
        f, h, gain, post, variance = window(dt, q, p, qg)
        if matched:
            motion_noise = jerk[step] @ factor.T
            observation = truth @ h+motion_noise[:,2]+math.sqrt(qg/dt)*gyro[step]
            truth = truth @ f.T+motion_noise[:,:2]
        else:
            start, end = step*dt, (step+1)*dt
            average = (fixed_motion(end,case)[2]-fixed_motion(start,case)[2])/dt
            observation = average+math.sqrt(qg/dt)*gyro[step]
            truth = np.tile(np.array(fixed_motion(end,case)[:2]), (n,1))
        residual = observation-mean @ h
        mean = mean @ f.T+residual[:,None]*gain
        p = post
        normalized = residual/math.sqrt(variance)
        sums += normalized
        squares += normalized**2
        for j, lag in enumerate(lags):
            if step >= lag:
                products[j] += normalized*ring[(step-lag)%len(ring)]
                product_count[j] += 1
        ring[step%len(ring)] = normalized
        error = truth-mean
        error_squares += np.mean(error**2,axis=0)
        sigma_squares += np.diag(p)
        maximum_mean_error = np.maximum(maximum_mean_error, np.abs(error.mean(axis=0)))
        if step+1 in checkpoints:
            summary, error = score(checkpoints[step+1], truth, mean, p, normalized)
            saved.append(summary)
            errors.append(error)
    name = f"{kind}-{case}-q{q:.9g}"
    trial_path = output/f"{name}-trials.npz"
    np.savez_compressed(trial_path, seed=np.array(seeds), epochs=np.array(spec["checkpoints_s"]),
                        errors=np.stack(errors,axis=1), innovation_mean=sums/steps,
                        innovation_second_moment=squares/steps,
                        innovation_lag_product=products/product_count[:,None])
    return {"kind":kind,"case":case,"q_j_rad2_s5":q,"status":"complete",
            "requested_runs":n,"valid_runs":n,"failed_runs":0,"scope":spec["scope"],
            "time_averaged_actual_mse":(error_squares/steps).tolist(),
            "time_averaged_predicted_variance":(sigma_squares/steps).tolist(),
            "maximum_absolute_ensemble_mean_error":maximum_mean_error.tolist(),
            "checkpoints":saved,
            "innovation_mean_by_seed":interval(sums/steps),
            "innovation_second_moment_by_seed":interval(squares/steps),
            "innovation_lag_products_by_seed":[
                {"lag":lag,**interval(products[j]/product_count[j])} for j,lag in enumerate(lags)],
            "trial_metrics_file":trial_path.name}

def algebra_checks():
    """Covariance/conditioning identities plus explicit wrong-model controls."""
    dt, split, q, qg = .8, .23, .3, .02
    f, covariance = segment(dt,q)
    f1,q1 = segment(split,q)
    f2,q2 = segment(dt-split,q)
    segment_error = float(np.max(np.abs(f-f2@f1)))
    covariance_error = float(np.max(np.abs(covariance-(f2@q1@f2.T+q2))))
    assert max(segment_error,covariance_error) < 1e-14
    factor = jerk_draw_factor(dt,q)
    scaled = np.diag([1.,1.,1/dt])@covariance@np.diag([1.,1.,1/dt])
    factor_error = float(np.max(np.abs(factor@factor.T-scaled)))
    assert factor_error < 1e-14
    prior = np.array([[.4,.12],[.12,.3]])
    initial = np.array([.3,-.2])
    transition,h,gain,post,s = window(dt,q,prior,qg)
    mapping = np.array([[1.,dt],[0.,1.],[1.,dt/2]])
    joint = mapping@prior@mapping.T+scaled
    innovation = joint[2,2]+qg/dt
    expected_post = joint[:2,:2]-np.outer(joint[:2,2],joint[:2,2])/innovation
    assert np.max(np.abs(post-expected_post)) < 1e-14
    assert np.max(np.abs(gain-joint[:2,2]/innovation)) < 1e-14
    dropped = transition@prior@h
    wrong_post = joint[:2,:2]-np.outer(dropped,dropped)/innovation
    dropped_cross_gap = float(np.max(np.abs(wrong_post-post)))
    assert dropped_cross_gap > 1e-3
    wrong_sign_cross = transition@prior@h-scaled[:2,2]
    wrong_sign_gain_gap = float(np.max(np.abs(wrong_sign_cross/innovation-gain)))
    assert wrong_sign_gain_gap > 1e-2
    wrong_noise_gap = float(np.max(np.abs(window(dt,q,prior,qg*dt*dt)[3]-post)))
    assert wrong_noise_gap > 1e-4
    average_minus_endpoint = float(h@initial-(transition@initial)[0])
    assert abs(average_minus_endpoint+dt*initial[1]/2) < 1e-14
    # A fixed held-rate model commutes with propagation under one linearization.
    held_f = np.array([[1.,dt],[0.,1.]])
    held_h = np.array([0.,1.])
    held_s = float(held_h@prior@held_h+.03)
    conditioned = prior-np.outer(prior@held_h,prior@held_h)/held_s
    after = held_f@prior@held_f.T
    after_h = held_h@np.linalg.inv(held_f)
    cross = after@after_h
    after -= np.outer(cross,cross)/(after_h@cross+.03)
    commuting_error = float(np.max(np.abs(after-held_f@conditioned@held_f.T)))
    assert commuting_error < 1e-14
    rejected_indefinite = False
    try:
        score(0.,np.zeros((2,2)),np.zeros((2,2)),np.array([[1.,2.],[2.,1.]]))
    except np.linalg.LinAlgError:
        rejected_indefinite = True
    assert rejected_indefinite
    raw_map = np.array([[1.,0.,0.],[-1.,1.,0.],[0.,0.,1.]])
    raw_prior = raw_map@np.diag([.09,1.,1.])@raw_map.T
    assert abs(raw_prior[0,1]+.09) < 1e-15
    assert abs(raw_prior[0,0]+raw_prior[1,1]+2*raw_prior[0,1]-1.) < 1e-15
    result = {"segmented_mean_map_max_error":segment_error,
              "segmented_covariance_max_error":covariance_error,
              "shared_factor_max_error":factor_error,
              "held_rate_precondition_vs_postcondition_covariance_error":commuting_error,
              "negative_control_dropped_end_mean_cross_covariance_gap":dropped_cross_gap,
              "negative_control_wrong_process_cross_sign_gain_gap":wrong_sign_gain_gap,
              "negative_control_wrong_noise_averaging_covariance_gap":wrong_noise_gap,
              "indefinite_full_covariance_rejected_without_jitter":rejected_indefinite,
              "raw_rate_bias_prior_transformation_checked":True,
              "known_acceleration_average_minus_endpoint":average_minus_endpoint}
    result.update(clone_checks(prior,dt,split,q,qg))
    return result

def clone_checks(prior,dt,split,q,qg):
    """Saved interior and endpoint, jointly conditioned by one gyro average."""
    f1,q1 = segment(split,q)
    f2,q2 = segment(dt-split,q)
    initial = np.zeros((3,3)); initial[:2,:2] = prior
    middle = f1@initial@f1.T+q1
    end = f2@middle@f2.T+q2
    cross = f2@middle[:,:2]
    both = np.block([[end,cross],[cross.T,middle[:2,:2]]])
    maps = np.zeros((2,5)); maps[0,2] = 1/dt; maps[1,3] = 1.; maps[1,4] = .17
    noise, residual = np.diag([qg/dt,.04]), np.array([.09,-.13])
    s = maps@both@maps.T+noise
    c = both@maps.T
    batch_delta = c@np.linalg.solve(s,residual)
    batch_cov = both-c@np.linalg.solve(s,c.T)
    gyro_cov = both-np.outer(c[:,0],c[:,0])/s[0,0]
    gyro_delta = c[:,0]/s[0,0]*residual[0]
    z_cross = gyro_cov@maps[1]
    z_var = float(maps[1]@z_cross+noise[1,1])
    seq_delta = gyro_delta+z_cross/z_var*(residual[1]-maps[1]@gyro_delta)
    seq_cov = gyro_cov-np.outer(z_cross,z_cross)/z_var
    assert np.max(np.abs(seq_delta-batch_delta)) < 1e-13
    assert np.max(np.abs(seq_cov-batch_cov)) < 1e-13
    missing_gap = float(np.linalg.norm(c[:,1]-z_cross))
    assert missing_gap > 1e-2
    return {"batch_sequential_mean_max_error":float(np.max(np.abs(seq_delta-batch_delta))),
            "batch_sequential_covariance_max_error":float(np.max(np.abs(seq_cov-batch_cov))),
            "negative_control_missing_clone_gyro_conditioning_cross_gap":missing_gap}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=Path(__file__).with_name("rate_acceleration_protocol.json"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    checks = algebra_checks()
    if args.self_test:
        print(json.dumps(checks,indent=2))
        return
    if args.output is None:
        parser.error("--output is required for a study")
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory; preserve previous evidence")
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True)
    shutil.copyfile(args.protocol,args.output/"protocol.json")
    shutil.copyfile(__file__,args.output/"reference_source.py")
    result = {"protocol":protocol,"algebra_checks":checks,
              "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "protocol_sha256":hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
              "numpy_version":np.__version__,"cases":[],"failures":[],
              "scope":"Exact linear Gaussian implementation checks plus separately labeled deterministic motion/prior stresses; no full-navigation or production qualification."}
    for q in protocol["q_j_grid_rad2_s5"]:
        for kind,case in [("matched","white_jerk")]+[("stress",c) for c in protocol["stress"]["cases"]]:
            try:
                report = run_case(protocol,kind,case,q,args.output)
                result["cases"].append(report)
                print(f"Complete {kind}/{case}, q_j={q:.9g}, n={report['valid_runs']}",flush=True)
            except (ValueError,AssertionError,np.linalg.LinAlgError,FloatingPointError) as error:
                failure = {"kind":kind,"case":case,"q_j_rad2_s5":q,
                           "requested_runs":protocol[kind]["runs"],"reason":str(error)}
                result["failures"].append(failure)
                print("FAILED "+json.dumps(failure),flush=True)
            (args.output/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    text = ["# Exact rate/acceleration reference", "", result["scope"], "",
            "All parameters were frozen before running. Matched rows change true q with assumed q; stresses share truth and noise across q.", "",
            "| Population | Case | q_j | Rate RMS | Alpha RMS | Final NEES / 2 | Final rate / alpha 95% coverage |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for case in result["cases"]:
        final = case["checkpoints"][-1]
        mse = case["time_averaged_actual_mse"]
        text.append(f"| {case['kind']} n={case['valid_runs']} | {case['case']} | {case['q_j_rad2_s5']:.9g} | "
                    f"{math.sqrt(mse[0]):.6g} | {math.sqrt(mse[1]):.6g} | {final['mean_nees']/2:.5f} | "
                    f"{final['coverage95'][0]['probability']:.4f} / {final['coverage95'][1]['probability']:.4f} |")
    text.extend(["", "Rate/alpha RMS above average actual squared error over all scored physical steps, not only the final checkpoint.",
                 "Independent replication counts are trials. Innovation intervals summarize per-trial moments/lag products, not independent time samples.",
                 "Reference confidence intervals and covariance tests are pointwise. Deterministic stress coverage is not a matched-Bayes null.",
                 "", "Failures: "+json.dumps(result["failures"]), ""])
    (args.output/"summary.md").write_text("\n".join(text))
    if result["failures"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
