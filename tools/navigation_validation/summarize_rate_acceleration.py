#!/usr/bin/env python3
"""Pointwise host rate/acceleration diagnostics and guarded discovery ranking.

Matched full27 scores are recomputed from exact exported covariance blocks.
No covariance jitter; no independent-time or suite-wide confidence claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2
from summarize_joint_rate import coverage_result, mean_interval, summarize_case, write_csv

def whiten(error,covariance):
    error,covariance=np.asarray(error,float),np.asarray(covariance,float)
    d=len(error)
    if error.shape!=(d,) or covariance.shape!=(d,d):
        raise ValueError("incorrect error/covariance shape")
    if not np.all(np.isfinite(error)) or not np.all(np.isfinite(covariance)):
        raise ValueError("nonfinite error/covariance")
    if not np.all(np.diag(covariance)>0):
        raise ValueError("nonpositive covariance diagonal")
    scale=np.sqrt(np.diag(covariance))
    normalized=covariance/scale[:,None]/scale[None,:]
    asymmetry=float(np.max(np.abs(normalized-normalized.T)))
    if asymmetry>1e-6:
        raise ValueError("asymmetric covariance")
    lower=np.linalg.cholesky(.5*(normalized+normalized.T))
    whitened=solve_triangular(lower,error/scale,lower=True)
    if not np.all(np.isfinite(whitened)):
        raise ValueError("nonfinite whitened error")
    return whitened,asymmetry

def quadratic(error,covariance):
    whitened,asymmetry=whiten(error,covariance)
    value=float(whitened@whitened)
    if not math.isfinite(value):
        raise ValueError("nonfinite NEES")
    return value,asymmetry

def whitened_diagnostics(values,dimensions,infer):
    """Sample second moments, retaining correlations that a trace can hide."""
    n=len(values)
    if not n:
        return {"valid_runs":0,"mean":None,"mean_interval95":None,
                "second_moment":None,"centered_covariance_divided_by_n":None,
                "global_mean_diagnostic":None}
    w=np.asarray(values,float).reshape(n,dimensions)
    mean=w.mean(axis=0)
    second=w.T@w/n
    centered=(w-mean).T@(w-mean)/n
    eigenvalues=np.linalg.eigvalsh(second)
    offdiagonal=second.copy();np.fill_diagonal(offdiagonal,0.)
    index=np.unravel_index(np.argmax(np.abs(offdiagonal)),offdiagonal.shape)
    intervals=[mean_interval(w[:,axis],infer)["interval95"] for axis in range(dimensions)]
    mean_quadratic=float(n*(mean@mean))
    if not math.isfinite(mean_quadratic): raise ValueError("nonfinite global whitened-mean quadratic")
    global_mean={"statistic_n_times_squared_mean_norm":mean_quadratic,"null_dimensions":dimensions,
        "central95_gaussian_reference":chi2.ppf([.025,.975],dimensions).tolist() if infer else None,
        "upper95_gaussian_threshold":float(chi2.ppf(.95,dimensions)) if infer else None,
        "upper_tail_gaussian_p":float(chi2.sf(mean_quadratic,dimensions)) if infer else None,
        "numerical_failure":None,
        "scope":"At one fixed epoch, N*||mean(w)||^2 is chi-square(d) if independent whitened errors are exactly N(0,I). This uses the stated identity-covariance null, not an estimated-covariance Hotelling statistic. Nonlinear-filter Gaussianity is an assumption. These diagnostics were added after earlier results; they are exploratory, pointwise, and neither time/model comparisons nor selected coordinates have simultaneous control."}
    return {"valid_runs":n,"mean":mean.tolist(),"mean_interval95":intervals,
        "second_moment":second.tolist(),"centered_covariance_divided_by_n":centered.tolist(),
        "global_mean_diagnostic":global_mean,
        "second_moment_eigenvalues":eigenvalues.tolist(),
        "maximum_absolute_offdiagonal":{"row":int(index[0]),"column":int(index[1]),
            "value":float(offdiagonal[index])},
        "frobenius_squared_second_moment_minus_identity":float(np.sum((second-np.eye(dimensions))**2)),
        "iid_gaussian_expected_frobenius_squared":dimensions*(dimensions+1)/n if infer else None,
        "scope":"Independent-seed, lower-triangular Cholesky-whitened error coordinates in reported state order. Mean intervals are pointwise t/CLT approximations. Matrix entries, eigenvalues and selected directions are descriptive, not simultaneous tests. The Frobenius expectation is only an iid standard-Gaussian reference; finite samples have eigenvalue spread even with exact covariance."}

def nees_summary(values,dimensions,infer):
    n=len(values)
    return {"dimensions":dimensions,"valid_runs":n,
        "mean_nees":float(np.mean(values)) if n else None,
        "nees_per_dimension":float(np.mean(values)/dimensions) if n else None,
        "gaussian_reference95":(chi2.ppf([.025,.975],dimensions*n)/(dimensions*n)).tolist()
            if n and infer else None}

def marginal_summary(errors,covariances,infer):
    n,d=errors.shape
    result=[]
    for axis in range(d):
        e,variance=errors[:,axis],covariances[:,axis,axis]
        result.append({"component":axis,"mean_error":mean_interval(e,infer),
            "rmse":float(np.sqrt(np.mean(e*e))) if n else None,
            "centered_rms":float(np.std(e)) if n else None,
            "predicted_rms_sigma":float(np.sqrt(np.mean(variance))) if n else None,
            "mean_squared_normalized_error":float(np.mean(e*e/variance)) if n else None,
            "coverage95":coverage_result(e,np.sqrt(variance),.95,infer)})
    return result

def motion_point(records,expected,dt,timing_rejections,infer_allowed=True):
    seen,valid,duplicates,failures=set(),{},set(),[]
    for record in records:
        seed=record["seed"]
        if seed in seen:
            duplicates.add(seed); valid.pop(seed,None); continue
        seen.add(seed)
        try:
            error=np.asarray(record["motion_error"],float)
            p=np.asarray(record["motion_covariance"],float)
            if error.shape!=(6,) or p.shape!=(6,6):
                raise ValueError("motion shape must be 6 and 6x6")
            score,asymmetry=quadratic(error,p)
            valid[seed]=(error,p,score,asymmetry)
        except (TypeError,ValueError,KeyError,np.linalg.LinAlgError) as error:
            failures.append({"seed":seed,"reason":str(error)})
    missing,unexpected=sorted(expected-set(valid)),sorted(seen-expected)
    complete=infer_allowed and not(missing or unexpected or duplicates or failures or timing_rejections)
    seeds=sorted(valid)
    errors=np.array([valid[s][0] for s in seeds]).reshape(-1,6)
    cov=np.array([valid[s][1] for s in seeds]).reshape(-1,6,6)
    blocks={}
    for name,sl in (("rate",slice(0,3)),("alpha",slice(3,6))):
        blocks[name]=nees_summary([quadratic(e[sl],p[sl,sl])[0]
                                  for e,p in zip(errors,cov)],3,complete)
    projection=np.concatenate((np.eye(3),dt*np.eye(3)),axis=1)
    projected_error=errors@projection.T
    projected_cov=np.array([projection@p@projection.T for p in cov]).reshape(-1,3,3)
    return {"requested_runs":len(expected),"valid_runs":len(valid),
        "missing_or_invalid_seeds":missing,"unexpected_seeds":unexpected,
        "duplicates":sorted(duplicates),"failures":failures,"complete_population":complete,
        "timing_rejections":timing_rejections,
        "max_normalized_asymmetry":max((valid[s][3] for s in seeds),default=None),
        "coordinates":marginal_summary(errors,cov,complete),
        "motion6_nees":nees_summary([valid[s][2] for s in seeds],6,complete),
        "blocks":blocks,
        "rate_squared_norm_mse":float(np.mean(np.sum(errors[:,:3]**2,axis=1))) if seeds else None,
        "alpha_squared_norm_mse":float(np.mean(np.sum(errors[:,3:]**2,axis=1))) if seeds else None,
        "local_next_rate_mean_prediction_squared_norm_mse":
            float(np.mean(np.sum(projected_error**2,axis=1))) if seeds else None,
        "local_next_rate_mean_prediction_coordinates":marginal_summary(projected_error,projected_cov,complete),
        "prediction_scope":"Projects e_rate+T*e_alpha; excludes new future jerk."}

def joint_point(records,expected,recompute,timing_rejections,infer_allowed=True):
    seen,valid,duplicates,failures=set(),{},set(),[]
    whitened_by_seed={}
    maximum_gap=0.
    for record in records:
        seed=record["seed"]
        if seed in seen:
            duplicates.add(seed); valid.pop(seed,None); whitened_by_seed.pop(seed,None); continue
        seen.add(seed)
        try:
            reported=float(record["joint_nees"])
            if not math.isfinite(reported) or reported<0:
                raise ValueError("invalid reported full27 NEES")
            if recompute:
                nav=np.asarray(record["navigation_covariance"],float)
                cross=np.asarray(record["navigation_motion_cross_covariance"],float)
                motion=np.asarray(record["motion_covariance"],float)
                if nav.shape!=(21,21) or cross.shape!=(21,6) or motion.shape!=(6,6):
                    raise ValueError("invalid full27 block shape")
                covariance=np.block([[nav,cross],[cross.T,motion]])
                error=np.r_[record["navigation_error"],record["motion_error"]]
                whitened,_=whiten(error,covariance)
                value=float(whitened@whitened)
                if not math.isfinite(value): raise ValueError("nonfinite recomputed full27 NEES")
                gap=abs(value-reported)/max(1.,abs(value),abs(reported))
                maximum_gap=max(maximum_gap,gap)
                if gap>1e-6:
                    raise ValueError(f"reported/recomputed full27 NEES mismatch {gap}")
            else:
                value=reported
            valid[seed]=value
            if recompute: whitened_by_seed[seed]=whitened
        except (TypeError,ValueError,KeyError,np.linalg.LinAlgError) as error:
            failures.append({"seed":seed,"reason":str(error)})
    missing,unexpected=sorted(expected-set(valid)),sorted(seen-expected)
    complete=infer_allowed and not(missing or unexpected or duplicates or failures or timing_rejections)
    return {**nees_summary(list(valid.values()),27,complete),
        "source":"independently recomputed exact nav/motion/cross blocks" if recompute else "reported full27 quadratic form",
        "complete_population":complete,"missing_or_invalid_seeds":missing,
        "unexpected_seeds":unexpected,"duplicates":sorted(duplicates),"failures":failures,
        "max_reported_recomputed_relative_gap":maximum_gap if recompute else None,
        "whitened_error_diagnostics":whitened_diagnostics(
            [whitened_by_seed[seed] for seed in sorted(valid)],27,complete) if recompute else None}

def gyro_innovations(records,expected,expected_count,infer_allowed):
    """Confidence uses seed-level moments, never the count of time samples."""
    seen,valid,duplicates,failures=set(),{},set(),[]
    for record in records:
        seed=record["seed"]
        if seed in seen:
            duplicates.add(seed); valid.pop(seed,None); continue
        seen.add(seed)
        if (not record.get("completed") or record.get("invalid_count",0)
                or record.get("count")!=expected_count):
            failures.append({"seed":seed,"reason":"incomplete or invalid gyro trace",
                             "count":record.get("count"),"invalid_count":record.get("invalid_count"),
                             "first_failure":record.get("first_failure")})
            continue
        valid[seed]=record
    missing,unexpected=sorted(expected-set(valid)),sorted(seen-expected)
    infer=infer_allowed and not(missing or unexpected or duplicates or failures)
    metrics=[]
    def add_metric(name,extract):
        values,invalid=[],[]
        for seed in sorted(valid):
            try:
                value=float(extract(valid[seed]))
                if not math.isfinite(value): raise ValueError("nonfinite moment")
                values.append(value)
            except (KeyError,IndexError,TypeError,ValueError,StopIteration,ZeroDivisionError):
                invalid.append(seed)
        metrics.append({"name":name,"independent_seeds":len(values),"invalid_seeds":invalid,
                        **mean_interval(values,infer and not invalid)})
    add_metric("mean_nis_per_dimension",lambda r:r["mean_nis"]/3)
    for axis in range(3):
        add_metric(f"mean_whitened_{axis}",lambda r,a=axis:r["whitened_mean"][a])
        add_metric(f"second_moment_{axis}",lambda r,a=axis:r["whitened_second_moment"][a][a])
        for lag in (1,2,5,10):
            def product(r,a=axis,l=lag):
                row=next(x for x in r["lags"] if x["lag"]==l)
                if row["pair_count"]!=expected_count-l: raise ValueError("wrong lag pair count")
                return row["sum_products"][a]/row["pair_count"]
            add_metric(f"lag_{lag}_uncentered_product_{axis}",product)
            add_metric(f"lag_{lag}_centered_correlation_{axis}",
                lambda r,a=axis,l=lag:next(x for x in r["lags"] if x["lag"]==l)["centered_correlation"][a])
    return {"scope":"Intervals over independent seed-level trace summaries; time samples remain dependent.",
        "complete_population":infer and all(not m["invalid_seeds"] for m in metrics),
        "requested_runs":len(expected),"valid_runs":len(valid),
        "missing_or_invalid_seeds":missing,"unexpected_seeds":unexpected,
        "duplicates":sorted(duplicates),"failures":failures,"metrics":metrics}

def receiver_innovations(trials,expected,expected_count,infer_allowed):
    """Summarize each marginal GNSS innovation type without gate selection."""
    output=[]
    for kind in ("gnss_position","gnss_velocity"):
        by_seed,duplicates,failures={},set(),[]
        for trial in trials:
            seed=trial["seed"]
            if seed in by_seed:
                duplicates.add(seed)
            rows=[r for r in trial.get("innovation_moments",[]) if r["kind"]==kind]
            if len(rows)!=1 or rows[0]["count"]!=expected_count:
                failures.append({"seed":seed,"reason":"missing/duplicate/wrong-length GNSS innovation trace"})
                continue
            by_seed[seed]=rows[0]
        missing=sorted(expected-set(by_seed))
        unexpected=sorted(set(by_seed)-expected)
        infer=infer_allowed and not(missing or unexpected or duplicates or failures)
        metrics=[]
        specifications=[("mean_nis_per_dimension",lambda r:r["mean_dimension_normalized_nis"])]
        for axis in range(3):
            specifications.extend([
                (f"mean_whitened_{axis}",lambda r,a=axis:r["mean_whitened"][a]),
                (f"second_moment_{axis}",lambda r,a=axis:r["mean_squared_whitened"][a]),
                (f"lag_1_uncentered_product_{axis}",lambda r,a=axis:r["lag_one_product"][a])])
        for name,extract in specifications:
            values,invalid=[],[]
            for seed,row in sorted(by_seed.items()):
                try:
                    value=float(extract(row))
                    if not math.isfinite(value): raise ValueError("nonfinite moment")
                    if name.startswith("lag") and row["lag_one_pairs"]!=expected_count-1:
                        raise ValueError("wrong lag pair count")
                    values.append(value)
                except (KeyError,IndexError,TypeError,ValueError):
                    invalid.append(seed)
            metrics.append({"name":name,"independent_seeds":len(values),"invalid_seeds":invalid,
                            **mean_interval(values,infer and not invalid)})
        output.append({"kind":kind,"complete_population":infer and all(not m["invalid_seeds"] for m in metrics),"valid_runs":len(by_seed),
            "missing_or_invalid_seeds":missing,"unexpected_seeds":unexpected,
            "duplicates":sorted(duplicates),"failures":failures,"metrics":metrics,
            "accepted_count_by_seed":{str(s):r["accepted_count"] for s,r in sorted(by_seed.items())},
            "scope":"Independent seed-level pre-gate marginal summaries. Position and velocity NIS are not summed."})
    return output

def truth_refinement(trials,numerical_protocol):
    mapping={
        "max_position_difference_m":"truth_refinement_max_position_m",
        "max_gnss_position_difference_m":"truth_refinement_max_position_m",
        "max_velocity_difference_mps":"truth_refinement_max_velocity_mps",
        "max_gnss_velocity_difference_mps":"truth_refinement_max_velocity_mps",
        "max_rotation_difference_rad":"truth_refinement_max_rotation_rad",
        "max_gnss_acceleration_difference_mps2":"truth_refinement_max_gnss_acceleration_mps2"}
    maxima={key:0. for key in mapping}
    failures=[]
    for trial in trials:
        row=trial.get("truth_refinement")
        if row is None:
            failures.append({"seed":trial["seed"],"reason":"missing truth refinement"})
            continue
        if not (row.get("same_physical_endpoint_and_integral_draws")
                and row.get("shared_exact_aperture_means")):
            failures.append({"seed":trial["seed"],"reason":"refinement path/sample pairing absent"})
        for key,bound in mapping.items():
            value=row.get(key)
            if value is None or not math.isfinite(value) or value<0:
                failures.append({"seed":trial["seed"],"reason":f"invalid {key}"})
                continue
            maxima[key]=max(maxima[key],value)
            if bound in numerical_protocol and value>numerical_protocol[bound]:
                failures.append({"seed":trial["seed"],"reason":f"{key} exceeds frozen gate",
                                 "observed":value,"maximum":numerical_protocol[bound]})
    status="fail" if failures else "pass" if trials and all(
        bound in numerical_protocol for bound in mapping.values()) else "pending"
    return {"status":status,"maxima":maxima,"failures":failures,
        "scope":"Observed paired mesh sensitivity; not an analytic bound on omitted continuous bridge fluctuations."}

def navigation_point(records,expected,infer_allowed):
    seen,valid,duplicates,failures=set(),{},set(),[]
    for row in records:
        seed=row["seed"]
        if seed in seen:
            duplicates.add(seed); valid.pop(seed,None); continue
        seen.add(seed)
        try:
            e=np.asarray(row["navigation_error"],float)
            p=np.asarray(row["navigation_covariance"],float)
            if e.shape!=(21,) or p.shape!=(21,21): raise ValueError("invalid navigation shape")
            score,_=quadratic(e,p)
            valid[seed]=(e,p,score)
        except (KeyError,TypeError,ValueError,np.linalg.LinAlgError) as error:
            failures.append({"seed":seed,"reason":str(error)})
    missing,unexpected=sorted(expected-set(valid)),sorted(seen-expected)
    complete=infer_allowed and not(missing or unexpected or duplicates or failures)
    errors=np.array([valid[s][0] for s in sorted(valid)]).reshape(-1,21)
    cov=np.array([valid[s][1] for s in sorted(valid)]).reshape(-1,21,21)
    return {"complete_population":complete,"valid_runs":len(valid),"failures":failures,
        "missing_or_invalid_seeds":missing,"unexpected_seeds":unexpected,"duplicates":sorted(duplicates),
        "coordinates":marginal_summary(errors,cov,complete),
        "navigation21_nees":nees_summary([x[2] for x in valid.values()],21,complete)}

def reported_navigation_whitening(case):
    checkpoint=max(case["checkpoints"],key=lambda p:p["epoch_s"])
    state=checkpoint["state"]
    mean=state.get("mean_whitened_error")
    second=state.get("whitened_error_second_moment")
    complete=(case["completed_runs"]==case["requested_runs"]==state["valid_runs"]
        and not case["failures"] and not case["timing_rejections"]
        and not checkpoint["missing_runs"] and not state["failed_runs"])
    eigenvalues=None
    if second is not None:
        matrix=np.asarray(second,float)
        if matrix.shape==(21,21) and np.all(np.isfinite(matrix)):
            eigenvalues=np.linalg.eigvalsh(.5*(matrix+matrix.T)).tolist()
    return {"dimensions":21,"epoch_s":checkpoint["epoch_s"],"valid_runs":state["valid_runs"],
        "complete_population":complete,"mean":mean,"second_moment":second,
        "second_moment_eigenvalues":eigenvalues,
        "source":"Existing host navigation21 accumulator; marginal navigation covariance, not full27.",
        "scope":"Reported moments and eigenvalues are descriptive. Finite-sample eigenvalue spread is expected; no simultaneous qualification claim."}

def deterministic_report(label,report):
    settings=report["settings"]
    configuration=settings.get("rate_acceleration")
    if configuration is None: return []
    result=[]
    for case in report["cases"]:
        expected=set(range(settings["first_seed"],settings["first_seed"]+case["requested_runs"]))
        timing=case["timing_rejections"]
        complete=(case["completed_runs"]==case["requested_runs"]==settings["runs"]
                  and not case["failures"] and not timing)
        # This runner exports initial navigation, but its motion diagnostics
        # are requested only after propagation on the fixed checkpoint grid.
        epochs=sorted({float(p["epoch_s"]) for p in case["checkpoints"] if p["epoch_s"]>0})
        by_time={epoch:[] for epoch in epochs}
        for row in case.get("rate_acceleration_checkpoints",[]):
            adapted={**row,"motion_error":row["rate_error_rad_s"]+row["acceleration_error_rad_s2"]}
            by_time.setdefault(float(row["epoch_s"]),[]).append(adapted)
        points=[]
        for epoch,rows in sorted(by_time.items()):
            points.append({"epoch_s":epoch,
                "motion":motion_point(rows,expected,1/settings["imu_hz"],timing,complete),
                "joint27":joint_point(rows,expected,False,timing,complete)})
        try:
            legacy=summarize_case(label,case,settings,[-.02,.02],report)
            height=legacy["height"]
            height["rate_checkpoint_field_present"]="rate_acceleration_checkpoints" in case
            height["joint_nees_field_present"]=any("joint_nees" in x for x in case.get("rate_acceleration_checkpoints",[]))
            navigation={"coordinates":legacy["coordinates"],"groups":legacy["groups"],
                "whitened_error_diagnostics":reported_navigation_whitening(case)}
            intervals=legacy["height_intervals"]
        except (KeyError,TypeError,ValueError,StopIteration) as error:
            height={"complete_population":False,"error":str(error)}
            navigation={}; intervals=[]
        result.append({"campaign":label,"kind":"deterministic_motion_stress",
            "scenario":case["scenario"],"settings":settings,
            "q_j":configuration["jerk_density_rad2_s5"],
            "integration_substeps":configuration["integration_substeps"],
            "duration_s":case["duration_s"],"requested_runs":case["requested_runs"],
            "completed_runs":case["completed_runs"],"case_population_complete":complete,
            "failures":case["failures"],"timing_rejections":timing,
            "expected_checkpoint_epochs_s":epochs,"checkpoints":points,
            "motion_checkpoint_scope":"Post-initial checkpoints; this runner does not export an initial motion score.",
            "height":height,"height_intervals":intervals,"navigation_final":navigation,
            "gyro_innovations":gyro_innovations(case.get("gyro_innovations",[]),expected,
                round(case["duration_s"]*settings["imu_hz"]),complete),
            "scope":"Fixed motion outside the stochastic rate prior. Coverage is empirical stress performance, not a matched-Bayes null."})
    return result

def matched_report(label,report,host_protocol):
    settings=report["settings"]
    expected=set(range(settings["first_seed"],settings["first_seed"]+report["requested_runs"]))
    trials=report["trials"]
    seen,duplicates=set(),set()
    for trial in trials:
        if trial["seed"] in seen: duplicates.add(trial["seed"])
        seen.add(trial["seed"])
    missing,unexpected=sorted(expected-seen),sorted(seen-expected)
    failures=[{"seed":t["seed"],"failure":t.get("failure")} for t in trials
              if not t["completed"] or t.get("failure")]
    timing=report["timing_rejections"]
    complete=(not(missing or unexpected or duplicates or failures or timing)
              and report["completed_runs"]==report["requested_runs"]==settings["runs"]
              and report["failed_runs"]==0
              and all(t["completed_apertures"]==round(settings["duration_s"]*settings["imu_hz"])
                      and t["timing_rejections"]==0 for t in trials))
    refinement=truth_refinement(trials,host_protocol.get("numerical_gate",{}))
    infer=complete and refinement["status"]=="pass"
    epochs=report["expected_checkpoint_epochs_s"]
    by_time={float(epoch):[] for epoch in epochs}
    for trial in trials:
        for row in trial["checkpoints"]:
            by_time.setdefault(float(row["epoch_s"]),[]).append({**row,"seed":trial["seed"]})
    points=[]
    for epoch,rows in sorted(by_time.items()):
        points.append({"epoch_s":epoch,
            "motion":motion_point(rows,expected,1/settings["imu_hz"],timing,infer),
            "joint27":joint_point(rows,expected,True,timing,infer),
            "navigation":navigation_point(rows,expected,infer)})
    return [{"campaign":label,"kind":"matched_stochastic_motion_and_prior",
        "scenario":"matched_motion","settings":settings,
        "q_j":settings["jerk_density_rad2_s5"],"integration_substeps":settings["integration_substeps"],
        "duration_s":settings["duration_s"],"requested_runs":report["requested_runs"],
        "completed_runs":report["completed_runs"],"case_population_complete":complete,
        "missing_seeds":missing,"unexpected_seeds":unexpected,"duplicate_seeds":sorted(duplicates),
        "failures":failures,"timing_rejections":timing,"truth_refinement":refinement,
        "expected_checkpoint_epochs_s":epochs,"checkpoints":points,
        "gyro_innovations":gyro_innovations([t["gyro_innovations"] for t in trials],expected,
            round(settings["duration_s"]*settings["imu_hz"]),infer),
        "receiver_innovations":receiver_innovations(trials,expected,round(2*settings["duration_s"]),infer),
        "scope":report["statistical_scope"],"truth_contract":report["truth_contract"],
        "estimator_contract":report["estimator_contract"],"observation_contract":report["observation_contract"]}]

def guarded_selection(cases,selection,host_protocol,numerical_gate):
    """Frozen engineering exclusions precede an unnormalized error ranking."""
    chosen_steps=numerical_gate.get("chosen_integration_substeps")
    gate_status=numerical_gate.get("status","pending")
    candidates=[]
    for q in selection["q_j_grid_rad2_s5"]:
        failures,pending=[],[]
        if gate_status=="fail": failures.append("frozen numerical refinement gate failed")
        elif gate_status!="pass" or chosen_steps is None:
            pending.append("numerical gate has not selected integration subdivisions")
        rows=[c for c in cases if c["kind"]=="deterministic_motion_stress"
              and math.isclose(c["q_j"],q,rel_tol=1e-12,abs_tol=0.)
              and (chosen_steps is None or c["integration_substeps"]==chosen_steps)
              and c["duration_s"]==selection["duration_s"]
              and c["requested_runs"]==selection["runs"]
              and c["settings"].get("first_seed")==selection["first_seed"]]
        worst=None
        resolved_undercoverage=[]
        height_guards=[]
        for scenario in selection["cases"]:
            matches=[c for c in rows if c["scenario"]==scenario]
            if not matches:
                pending.append(f"missing declared discovery population: {scenario}"); continue
            if len(matches)!=1:
                failures.append(f"duplicate discovery populations: {scenario}"); continue
            case=matches[0]
            if not case["case_population_complete"] or not case["gyro_innovations"]["complete_population"]:
                failures.append(f"incomplete/invalid campaign or gyro trace: {scenario}")
            if case["settings"].get("imu_hz")!=host_protocol.get("imu_hz"):
                failures.append(f"undeclared IMU cadence: {scenario}")
            if case["settings"].get("roll_pitch_amplitude_scale")!=host_protocol["discovery"]["roll_pitch_amplitude_scale"]:
                failures.append(f"undeclared motion amplitude: {scenario}")
            expected_epochs=set(range(10,selection["duration_s"]+1,10))|{selection["duration_s"]}
            points=[p for p in case["checkpoints"] if p["epoch_s"]>0]
            if {p["epoch_s"] for p in points}!=expected_epochs:
                failures.append(f"missing/unexpected post-initial checkpoints: {scenario}")
            for point in points:
                motion=point["motion"]
                if not motion["complete_population"] or not point["joint27"]["complete_population"]:
                    failures.append(f"invalid checkpoint population/covariance: {scenario}@{point['epoch_s']}")
                value=motion["rate_squared_norm_mse"]
                if value is not None and math.isfinite(value):
                    if worst is None or value>worst["rate_squared_norm_mse"]:
                        worst={"scenario":scenario,"epoch_s":point["epoch_s"],"rate_squared_norm_mse":value}
                for coordinate in motion["coordinates"][:3]:
                    interval=coordinate["coverage95"]["wilson_95_pointwise"]
                    if interval is not None and interval["upper"]<.92:
                        resolved_undercoverage.append({"scenario":scenario,"epoch_s":point["epoch_s"],
                            "component":coordinate["component"],"upper95":interval["upper"]})
            height=case["height"]
            interval=height.get("induced_error",{}).get("interval95")
            if not height.get("complete_population") or interval is None:
                failures.append(f"incomplete height population: {scenario}")
            else:
                outside=interval[1]<-.02 or interval[0]>.02
                height_guards.append({"scenario":scenario,"interval95":interval,"resolved_failure":outside})
                if outside: failures.append(f"resolved induced-height mean change outside +/-20 mm: {scenario}")
        if resolved_undercoverage:
            failures.append("resolved rate marginal undercoverage at one or more fixed checkpoints")
        status="disqualified" if failures else "pending" if pending else "eligible_provisional"
        candidates.append({"q_j":q,"integration_substeps":chosen_steps,"status":status,
            "failures":failures,"pending":pending,"resolved_rate_undercoverage":resolved_undercoverage,
            "height_guards":height_guards,"worst_checkpoint":worst})
    eligible=[c for c in candidates if c["status"]=="eligible_provisional"]
    unresolved=any(c["status"]=="pending" for c in candidates)
    eligible.sort(key=lambda c:c["worst_checkpoint"]["rate_squared_norm_mse"])
    winner=eligible[0] if eligible and not unresolved else None
    return {"status":"awaiting_complete_discovery_or_numerics" if unresolved else
            "provisional_choice_requires_fresh_validation" if winner else "no_eligible_candidate",
        "selected_q_j":winner["q_j"] if winner else None,"integration_substeps":chosen_steps,
        "candidates":candidates,"eligible_ranking":[c["q_j"] for c in eligible],
        "rule":"Frozen rate-only marginal undercoverage and induced-height guards; then worst post-initial physical rate squared-norm MSE. Alpha and covariance-normalized scores are separate diagnostics.",
        "scope":"Pointwise intervals are not simultaneous coverage. Inconclusive 32-seed guards remain provisionally eligible; selection is not statistical qualification.",
        "quiet_height_scope":"Post-stop height interval diagnostics are retained separately; the frozen selection guard uses final-minus-initial mean change."}

def frozen_held_out_evaluation(cases,protocol):
    """Describe an already frozen model; never select on validation data."""
    issues=[]
    if sorted(c["scenario"] for c in cases)!=sorted(protocol["cases"]):
        issues.append("missing, duplicate, or unexpected held-out maneuver")
    for case in cases:
        expected={"q_j":protocol["selected_q_j_rad2_s5"],"integration_substeps":protocol["integration_substeps"],
            "duration_s":protocol["duration_s"],"requested_runs":protocol["runs"]}
        for key,value in expected.items():
            if case.get(key)!=value: issues.append(f"{case['scenario']}: {key} differs from frozen protocol")
        for key,value in {"first_seed":protocol["first_seed"],"imu_hz":protocol["physical_settings"]["imu_hz"],
            "gnss_phase_s":protocol["physical_settings"]["gnss_physical_phase_s"],
            "roll_pitch_amplitude_scale":protocol["roll_pitch_amplitude_scale"]}.items():
            if case["settings"].get(key)!=value: issues.append(f"{case['scenario']}: settings.{key} differs")
        if (not case["case_population_complete"] or not case["gyro_innovations"]["complete_population"]
            or not case.get("height",{}).get("complete_population")
            or any(not p["motion"]["complete_population"] or not p["joint27"]["complete_population"]
                   for p in case["checkpoints"])):
            issues.append(f"{case['scenario']}: incomplete or invalid population")
    return {"status":"frozen_held_out_population_complete" if not issues else "frozen_held_out_population_issues",
        "selected_q_j":protocol["selected_q_j_rad2_s5"],"integration_substeps":protocol["integration_substeps"],
        "protocol":protocol,"issues":issues,"production_qualified":False,
        "selection_performed_from_held_out_results":False,
        "scope":"Choice predates these data. Complete means complete populations, not passed covariance qualification. State-level failures, inconclusive coverage, innovation color and broader numerical constraints remain relevant."}

def csv_rows(cases):
    checkpoints,coordinates,innovations=[],[],[]
    for case in cases:
        common={k:case[k] for k in ("campaign","kind","scenario","q_j","integration_substeps")}
        for point in case["checkpoints"]:
            motion,joint=point["motion"],point["joint27"]
            row={**common,"epoch_s":point["epoch_s"],"requested_runs":motion["requested_runs"],
                "valid_runs":motion["valid_runs"],"motion_population_complete":motion["complete_population"],
                "motion_missing_or_invalid_count":len(motion["missing_or_invalid_seeds"]),
                "motion_failure_count":len(motion["failures"]),
                "joint27_valid_runs":joint["valid_runs"],
                "joint27_missing_or_invalid_count":len(joint["missing_or_invalid_seeds"]),
                "joint27_failure_count":len(joint["failures"]),
                "joint27_population_complete":joint["complete_population"],
                "motion6_nees_per_dimension":motion["motion6_nees"]["nees_per_dimension"],
                "rate3_nees_per_dimension":motion["blocks"]["rate"]["nees_per_dimension"],
                "alpha3_nees_per_dimension":motion["blocks"]["alpha"]["nees_per_dimension"],
                "full27_nees_per_dimension":joint["nees_per_dimension"],
                "full27_reference95":joint["gaussian_reference95"],
                "motion6_reference95":motion["motion6_nees"]["gaussian_reference95"],
                "rate_squared_norm_mse":motion["rate_squared_norm_mse"],
                "alpha_squared_norm_mse":motion["alpha_squared_norm_mse"],
                "local_next_rate_mean_prediction_squared_norm_mse":motion["local_next_rate_mean_prediction_squared_norm_mse"],
                "full27_recomputed_relative_gap":joint["max_reported_recomputed_relative_gap"]}
            checkpoints.append(row)
            diagnostic=joint.get("whitened_error_diagnostics")
            if diagnostic and diagnostic.get("second_moment") is not None:
                row.update(full27_whitened_mean_norm=float(np.linalg.norm(diagnostic["mean"])),
                    full27_second_moment_min_eigenvalue=diagnostic["second_moment_eigenvalues"][0],
                    full27_second_moment_max_eigenvalue=diagnostic["second_moment_eigenvalues"][-1],
                    full27_maximum_absolute_offdiagonal=diagnostic["maximum_absolute_offdiagonal"],
                    full27_whitened_mean_quadratic=diagnostic["global_mean_diagnostic"]["statistic_n_times_squared_mean_norm"],
                    full27_whitened_mean_upper_tail_p=diagnostic["global_mean_diagnostic"]["upper_tail_gaussian_p"],
                    full27_frobenius_squared_minus_identity=diagnostic["frobenius_squared_second_moment_minus_identity"],
                    full27_iid_gaussian_expected_frobenius_squared=diagnostic["iid_gaussian_expected_frobenius_squared"])
            for coordinate in motion["coordinates"]:
                coverage=coordinate["coverage95"]
                coordinates.append({**common,"epoch_s":point["epoch_s"],
                    "component":coordinate["component"],"quantity":"physical_endpoint_rate" if coordinate["component"]<3 else "angular_acceleration",
                    "units":"rad/s" if coordinate["component"]<3 else "rad/s^2",
                    "mean_error":coordinate["mean_error"]["mean"],"mean_error_interval95":coordinate["mean_error"]["interval95"],
                    "rmse":coordinate["rmse"],"centered_rms":coordinate["centered_rms"],
                    "predicted_rms_sigma":coordinate["predicted_rms_sigma"],
                    "normalized_second_moment":coordinate["mean_squared_normalized_error"],
                    "coverage95":coverage["observed_probability"],"coverage95_interval":coverage["wilson_95_pointwise"],
                    "coverage95_assessment":coverage["assessment"],"valid_runs":coverage["valid_runs"],
                    "complete_population":motion["complete_population"]})
        for kind,summary in [("gyro",case["gyro_innovations"])]+[(r["kind"],r) for r in case.get("receiver_innovations",[])]:
            innovations.extend({**common,"innovation_kind":kind,"complete_population":summary["complete_population"],**m}
                               for m in summary["metrics"])
    return checkpoints,coordinates,innovations

def self_test():
    """Exact counterexamples for cross-covariance and population accounting."""
    p=np.eye(6); p[0,3]=p[3,0]=.8
    e=np.array([1.,0.,0.,-1.,0.,0.])
    score,_=quadratic(e,p)
    assert abs(score-10.)<1e-12
    assert abs(score-quadratic(e,np.eye(6))[0])>7.9
    for bad in (np.array([[1.,2.],[2.,1.]]),np.array([[1.,.1],[.2,1.]])):
        try: quadratic(np.ones(2),bad)
        except (ValueError,np.linalg.LinAlgError): pass
        else: raise AssertionError("invalid covariance accepted")
    rows=[{"seed":s,"motion_error":e.tolist(),"motion_covariance":p.tolist()} for s in (1,2)]
    complete=motion_point(rows,{1,2},.01,0)
    missing=motion_point(rows[:1],{1,2},.01,0)
    duplicate=motion_point(rows+[rows[0]],{1,2},.01,0)
    assert complete["complete_population"]
    assert not missing["complete_population"] and missing["missing_or_invalid_seeds"]==[2]
    assert missing["coordinates"][0]["mean_error"]["interval95"] is None
    assert missing["motion6_nees"]["gaussian_reference95"] is None
    assert duplicate["duplicates"]==[1] and duplicate["valid_runs"]==1
    cross=np.zeros((21,6)); cross[0,0]=.8
    pn=np.eye(21); pm=np.eye(6)
    en=np.zeros(21); en[0]=1.
    em=np.zeros(6); em[0]=-1.
    joint={"seed":1,"navigation_error":en.tolist(),"navigation_covariance":pn.tolist(),
        "motion_error":em.tolist(),"motion_covariance":pm.tolist(),
        "navigation_motion_cross_covariance":cross.tolist(),"joint_nees":10.}
    result=joint_point([joint],{1},True,0)
    assert result["complete_population"] and abs(result["mean_nees"]-10)<1e-12
    corrupted={**joint,"navigation_motion_cross_covariance":np.zeros((21,6)).tolist()}
    assert not joint_point([corrupted],{1},True,0)["complete_population"]
    hidden=np.array([[1.,.8],[.8,1.]])
    factor=np.linalg.cholesky(hidden)
    fixture=np.vstack((math.sqrt(2)*factor.T,-math.sqrt(2)*factor.T))
    diagnostic=whitened_diagnostics(fixture,2,True)
    assert np.allclose(diagnostic["second_moment"],hidden,rtol=0,atol=1e-14)
    assert abs(np.trace(diagnostic["second_moment"])/2-1)<1e-14
    assert abs(diagnostic["maximum_absolute_offdiagonal"]["value"]-.8)<1e-14
    shifted=whitened_diagnostics(fixture+[2.,-1.],2,False)
    assert np.allclose(shifted["centered_covariance_divided_by_n"],hidden,rtol=0,atol=1e-14)
    assert np.allclose(shifted["second_moment"],hidden+np.outer([2.,-1.],[2.,-1.]),rtol=0,atol=1e-14)
    assert shifted["mean_interval95"]==[None,None]
    assert abs(shifted["global_mean_diagnostic"]["statistic_n_times_squared_mean_norm"]-20.)<1e-12
    assert shifted["global_mean_diagnostic"]["upper_tail_gaussian_p"] is None
    cov=coverage_result(np.zeros(100),np.ones(100),.95,True)
    assert abs(cov["wilson_95_pointwise"]["lower"]-.9630065017930143)<1e-12
    selection={"q_j_grid_rad2_s5":[1e-4],"cases":["a"],"duration_s":10,"runs":2,"first_seed":1}
    host={"imu_hz":100,"discovery":{"roll_pitch_amplitude_scale":3}}
    ok_motion=motion_point([{**r,"motion_error":[0.]*6} for r in rows],{1,2},.01,0)
    case={"kind":"deterministic_motion_stress","q_j":1e-4,"integration_substeps":2,
        "duration_s":10,"requested_runs":2,"scenario":"a","case_population_complete":True,
        "settings":{"first_seed":1,"imu_hz":100,"roll_pitch_amplitude_scale":3},
        "gyro_innovations":{"complete_population":True},
        "height":{"complete_population":True,"induced_error":{"interval95":[-.01,.01]}},
        "checkpoints":[{"epoch_s":10,"motion":ok_motion,"joint27":{"complete_population":True}}]}
    pending=guarded_selection([case],selection,host,{})
    assert pending["selected_q_j"] is None
    gate={"status":"pass","chosen_integration_substeps":2}
    assert guarded_selection([case],selection,host,gate)["selected_q_j"]==1e-4
    case["height"]["induced_error"]["interval95"]=[.03,.04]
    assert guarded_selection([case],selection,host,gate)["status"]=="no_eligible_candidate"
    case["height"]["induced_error"]["interval95"]=[-.01,.01]
    case["checkpoints"][0]["motion"]["coordinates"][0]["coverage95"]["wilson_95_pointwise"]={"lower":.7,"upper":.9}
    assert guarded_selection([case],selection,host,gate)["selected_q_j"] is None
    return {"cross_covariance_counterexample_nees":score,
        "missing_and_duplicate_population_rejection":True,"indefinite_and_asymmetric_rejection":True,
        "full27_independent_cross_check":True,"wilson_constant":True,
        "whitened_second_moment_detects_correlation_hidden_by_nees_trace":True,
        "numerical_gate_pending_blocks_selection":True,"height_and_rate_guards_block_selection":True}

def concise_markdown(result):
    lines=["# Rate and angular-acceleration host diagnostics","",result["scope"],"",
        "| Campaign / scenario | N complete / requested | Final motion6 NEES / 6 | Final full27 NEES / 27 | Rate RMS norm | Alpha RMS norm |",
        "|---|---:|---:|---:|---:|---:|"]
    def fmt(value): return "unavailable" if value is None else f"{value:.6g}"
    for case in result["cases"]:
        point=case["checkpoints"][-1] if case["checkpoints"] else None
        if point is None: continue
        motion=point["motion"]
        rate=motion["rate_squared_norm_mse"]; alpha=motion["alpha_squared_norm_mse"]
        lines.append(f"| {case['campaign']} / {case['scenario']} | {case['completed_runs']} / {case['requested_runs']} | "
            f"{fmt(motion['motion6_nees']['nees_per_dimension'])} | {fmt(point['joint27']['nees_per_dimension'])} | "
            f"{fmt(math.sqrt(rate) if rate is not None else None)} | {fmt(math.sqrt(alpha) if alpha is not None else None)} |")
    lines.extend(["","Full27 values include navigation–motion cross-covariance. Matched reports are independently reassembled and scored in f64; motion and joint scores have separate validity counts.",
        "","These are pointwise summaries. Numeric chi-square bands are Gaussian references, not a proof that the nonlinear navigation posterior is Gaussian. Deterministic maneuver coverage diagnoses a deliberately mismatched motion prior.",
        "","## Frozen model decision","",result["selection"]["status"],"",
        f"Selected jerk density: {result['selection']['selected_q_j']}.","",
        "Every rate/alpha coordinate, checkpoint, failure, seed-level innovation interval, and guard reason is retained in summary.json and the CSV files. Missing numerical evidence prevents selection.",""])
    return "\n".join(lines)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,help="Recursively inspect report.json under one study stage")
    parser.add_argument("--report",type=Path,action="append",default=[])
    parser.add_argument("--output",type=Path)
    parser.add_argument("--host-protocol",type=Path,default=Path("target/rate-acceleration-study/host-protocol-v1.json"))
    parser.add_argument("--selection-protocol",type=Path,default=Path("target/rate-acceleration-study/selection-protocol-v1.json"))
    parser.add_argument("--numerical-gate",type=Path)
    parser.add_argument("--frozen-held-out-protocol",type=Path,
                        help="Evaluate the frozen choice without reranking held-out data")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    checks=self_test()
    if args.self_test:
        print(json.dumps(checks,indent=2)); return
    if args.output is None or (args.root is None and not args.report):
        parser.error("--output and either --root or --report are required")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh analysis directory to preserve previous summaries")
    host=json.loads(args.host_protocol.read_text())
    selection=json.loads(args.selection_protocol.read_text())
    gate=json.loads(args.numerical_gate.read_text()) if args.numerical_gate else {}
    paths=sorted(set(p.resolve() for p in args.report+
        (list(args.root.rglob("report.json")) if args.root else [])))
    cases,provenance,errors=[],[],[]
    for path in paths:
        try:
            raw=path.read_bytes(); report=json.loads(raw)
            provenance.append({"path":str(path),"sha256":hashlib.sha256(raw).hexdigest()})
            if "trials" in report and "expected_checkpoint_epochs_s" in report:
                cases.extend(matched_report(path.parent.name,report,host))
            elif "cases" in report and "settings" in report:
                cases.extend(deterministic_report(path.parent.name,report))
            else:
                raise ValueError("unrecognized host report schema")
        except (OSError,KeyError,TypeError,ValueError,np.linalg.LinAlgError) as error:
            errors.append({"path":str(path),"reason":str(error)})
    frozen=json.loads(args.frozen_held_out_protocol.read_text()) if args.frozen_held_out_protocol else None
    decision=frozen_held_out_evaluation(cases,frozen) if frozen else guarded_selection(cases,selection,host,gate)
    if errors:
        decision["status"]="input_report_failure"; decision["selected_q_j"]=None
    result={"schema_version":1,"scope":"Independent seeds, fixed checkpoints, pointwise intervals. Mean intervals use a Student-t/Gaussian or CLT approximation; chi-square bands are Gaussian reference diagnostics. No time-sample independence, successful-subset inference, silent covariance jitter, or blanket full-covariance qualification.",
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "helper_sha256":hashlib.sha256(Path(__file__).with_name("summarize_joint_rate.py").read_bytes()).hexdigest(),
        "host_protocol":host,"selection_protocol":selection,"numerical_gate":gate,
        "input_reports":provenance,"input_errors":errors,"self_test":checks,"cases":cases,"selection":decision}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.output/"summary.md").write_text(concise_markdown(result))
    for name,rows in zip(("checkpoints.csv","coordinates.csv","innovations.csv"),csv_rows(cases)):
        write_csv(args.output/name,rows)
    (args.output/"analysis_source.py").write_bytes(Path(__file__).read_bytes())
    (args.output/"joint_rate_helper.py").write_bytes(Path(__file__).with_name("summarize_joint_rate.py").read_bytes())
    print(json.dumps({"cases":len(cases),"input_errors":errors,"selection":decision["status"],
                      "output":str(args.output)},indent=2))

if __name__=="__main__":
    main()
