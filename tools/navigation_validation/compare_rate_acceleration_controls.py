#!/usr/bin/env python3
"""Frozen held-out navigation/height comparisons with paired physical seeds.

Paired confidence statements use exported height trajectories. Navigation
coordinates use each method's aggregate moments, without inventing missing
between-method error covariance. Old aperture means and new endpoint rates
are different quantities and are deliberately not compared here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from summarize_joint_rate import mean_interval,paired_height,summarize_case,write_csv
from summarize_rate_acceleration import reported_navigation_whitening

def method(settings):
    if settings.get("rate_acceleration") is not None: return "rate_acceleration_27"
    if settings.get("joint_rate_density") is not None: return "held_rate_24"
    return "production_21"

def protocol_issues(settings,case,protocol):
    expected={"runs":protocol["runs"],"first_seed":protocol["first_seed"],
        "imu_hz":protocol["physical_settings"]["imu_hz"],"duration_s":protocol["duration_s"],
        "gnss_phase_s":protocol["physical_settings"]["gnss_physical_phase_s"],
        "roll_pitch_amplitude_scale":protocol["roll_pitch_amplitude_scale"],"use_gnss_velocity":True}
    issues=[f"settings.{key}: {settings.get(key)!r} != {value!r}"
            for key,value in expected.items() if settings.get(key)!=value]
    if case["scenario"] not in protocol["cases"]: issues.append("undeclared maneuver")
    if case["duration_s"]!=protocol["duration_s"] or case["requested_runs"]!=protocol["runs"]:
        issues.append("case duration/population differs from protocol")
    if method(settings)=="rate_acceleration_27":
        candidate=settings["rate_acceleration"]
        if (candidate["integration_substeps"]!=protocol["integration_substeps"] or
            candidate["jerk_density_rad2_s5"]!=protocol["selected_q_j_rad2_s5"]):
            issues.append("candidate differs from frozen model choice")
    intensity=case.get("effective_truth_imu_white_intensity")
    physical=protocol["physical_settings"]
    expected_intensity=[physical["accelerometer_intensity_m2_s3"]]*3+[physical["gyro_intensity_rad2_s"]]*3
    if intensity is None or not np.allclose(intensity,expected_intensity,rtol=1e-6,atol=0):
        issues.append("physical IMU intensity differs from declared values")
    return issues

def navigation_mean_intervals(rows):
    result=[]
    for raw in rows:
        row=dict(raw); n=row["valid_runs"]
        interval=None
        if row["complete_population"] and n>=2:
            radius=float(student_t.ppf(.975,n-1)*row["centered_rms"]/math.sqrt(n-1))
            interval=[row["mean_error"]-radius,row["mean_error"]+radius]
        row["mean_error_interval95"]=interval
        if not row["complete_population"]:
            row["coverage95_lower"]=row["coverage95_upper"]=None
            row["coverage95_report_assessment"]="not_assessed_incomplete_population"
        result.append(row)
    return result

def quiet_pair(candidate,baseline,paired_complete):
    if candidate["case"]["scenario"]!="rate_transitions": return None
    maps=[]; failures=[]
    expected=set(candidate["endpoints"])
    for data in (candidate,baseline):
        traces={}
        for record in data["case"].get("height_learning",[]):
            seed=record["seed"]
            if seed in traces:
                failures.append({"seed":seed,"reason":"duplicate quiet height trajectory"}); continue
            points={}
            for point in record.get("checkpoints",[])+[record.get("final_state")]:
                if point is not None:
                    if point["epoch_s"] in points and points[point["epoch_s"]]!=point:
                        failures.append({"seed":seed,"reason":"conflicting height checkpoint"})
                    points[point["epoch_s"]]=point
            traces[seed]=points
        maps.append(traces)
    valid=[]
    for seed in sorted(expected):
        try:
            changes=[trace[seed][600.]["error_m"]-trace[seed][480.]["error_m"] for trace in maps]
            if not all(math.isfinite(x) for x in changes): raise ValueError("nonfinite quiet change")
            valid.append((seed,*changes))
        except (KeyError,TypeError,ValueError):
            failures.append({"seed":seed,"reason":"missing/invalid quiet endpoints"})
    infer=paired_complete and not failures and len(valid)==len(expected)
    a=np.array([row[1] for row in valid]); b=np.array([row[2] for row in valid])
    return {"start_s":480.,"end_s":600.,"paired_runs":len(valid),"complete_pair_population":infer,
        "failures":failures,"candidate_change_m":mean_interval(a,infer),
        "baseline_change_m":mean_interval(b,infer),
        "candidate_minus_baseline_change_m":mean_interval(a-b,infer)}

def load_reports(paths,protocol):
    cases={}; seen=set(); sources=[]; failures=[]
    for path in paths:
        try:
            raw=path.read_bytes(); report=json.loads(raw)
            sources.append({"path":str(path.resolve()),"sha256":hashlib.sha256(raw).hexdigest()})
            settings=report["settings"]; name=method(settings)
            for case in report["cases"]:
                key=(name,case["scenario"])
                if key in seen:
                    cases.pop(key,None)
                    raise ValueError(f"duplicate method/maneuver {key}")
                seen.add(key)
                issues=protocol_issues(settings,case,protocol)
                if issues:
                    failures.append({"path":str(path),"scenario":case["scenario"],"issues":issues})
                    continue
                summary=summarize_case(name,case,settings,[-.02,.02],report)
                summary["coordinates"]=navigation_mean_intervals(summary["coordinates"])
                for row in summary["groups"]:
                    if not row["complete_population"]: row["nees_reference_95"]=None
                summary["method"]=name; summary["protocol_issues"]=issues
                cases[key]=summary
        except (OSError,KeyError,TypeError,ValueError) as error:
            failures.append({"path":str(path),"reason":str(error)})
    return cases,sources,failures

def main():
    fixture={"valid_runs":3,"complete_population":True,"centered_rms":math.sqrt(2/3),"mean_error":2.}
    interval=navigation_mean_intervals([fixture])[0]["mean_error_interval95"]
    if not np.allclose(interval,mean_interval([1.,2.,3.],True)["interval95"],rtol=0,atol=1e-14):
        raise AssertionError("aggregate-moment mean interval disagrees with direct sample calculation")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root",type=Path,required=True)
    parser.add_argument("--control-root",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh comparison directory")
    protocol=json.loads(args.protocol.read_text())
    paths=sorted(set(args.candidate_root.rglob("report.json"))|set(args.control_root.rglob("report.json")))
    cases,sources,failures=load_reports(paths,protocol)
    expected={(name,scenario) for name in ("production_21","held_rate_24","rate_acceleration_27")
              for scenario in protocol["cases"]}
    missing=sorted(expected-set(cases)); unexpected=sorted(set(cases)-expected)
    comparisons=[]
    for scenario in protocol["cases"]:
        candidate=cases.get(("rate_acceleration_27",scenario))
        for name in ("production_21","held_rate_24"):
            baseline=cases.get((name,scenario))
            if candidate is None or baseline is None: continue
            contrast=paired_height(candidate,baseline)
            contrast["quiet_interval"]=quiet_pair(candidate,baseline,contrast["complete_pair_population"])
            comparisons.append(contrast)
    public=[]
    for (name,scenario),summary in sorted(cases.items()):
        public.append({"method":name,"scenario":scenario,"settings":summary["settings"],
            "protocol_issues":summary["protocol_issues"],"height":summary["height"],
            "height_intervals":summary["height_intervals"],
            "navigation_coordinates":summary["coordinates"],"navigation_blocks":summary["groups"],
            "navigation21_whitened_error_diagnostics":reported_navigation_whitening(summary["case"])})
    complete=(not(failures or missing or unexpected) and
              all(c["height"]["complete_population"] for c in public) and
              all(c["complete_pair_population"] and
                  (c["quiet_interval"] is None or c["quiet_interval"]["complete_pair_population"])
                  for c in comparisons) and len(comparisons)==2*len(protocol["cases"]))
    result={"scope":"Frozen independent held-out deterministic stresses. Height contrasts preserve paired seeds and initial endpoints; pointwise t/bootstrap intervals are not simultaneous. Navigation means/coverage are marginal per-method summaries, not paired-difference inference. Old24 aperture-mean rates are not compared to27 endpoint rates. Broader numerical and production qualification remain unresolved.",
        "protocol":protocol,"protocol_sha256":hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "input_reports":sources,"input_failures":failures,"missing_method_scenarios":missing,
        "unexpected_method_scenarios":unexpected,"complete_comparison_population":complete,
        "cases":public,"paired_height_comparisons":comparisons}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.output/"analysis_source.py").write_bytes(Path(__file__).read_bytes())
    (args.output/"joint_rate_helper.py").write_bytes(Path(__file__).with_name("summarize_joint_rate.py").read_bytes())
    (args.output/"rate_acceleration_helper.py").write_bytes(Path(__file__).with_name("summarize_rate_acceleration.py").read_bytes())
    write_csv(args.output/"paired_height.csv",comparisons)
    write_csv(args.output/"height_by_method.csv",[c["height"] for c in public])
    write_csv(args.output/"navigation_coordinates.csv",[r for c in public for r in c["navigation_coordinates"]])
    write_csv(args.output/"navigation_blocks.csv",[r for c in public for r in c["navigation_blocks"]])
    write_csv(args.output/"height_intervals.csv",[r for c in public for r in c["height_intervals"]])
    print(json.dumps({"cases":len(public),"comparisons":len(comparisons),
        "complete_comparison_population":complete,"failures":failures,"missing":missing,
        "output":str(args.output)},indent=2))

if __name__=="__main__":
    main()
