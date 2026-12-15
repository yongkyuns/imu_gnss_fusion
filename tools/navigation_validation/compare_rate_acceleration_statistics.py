#!/usr/bin/env python3
"""Paired numerical sensitivity of height and receiver-velocity diagnostics.

The finer result is not asserted converged. Intervals use paired independent
seeds, and all requested populations and physical pairing must be complete.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
from check_rate_acceleration_refinement import PHYSICAL_METADATA
from summarize_joint_rate import coverage_result, mean_interval, write_csv

def height_summary(error,sigma):
    return {"mean_error_m":mean_interval(error,True),
        "rmse_m":float(np.sqrt(np.mean(error**2))),
        "centered_rms_m":float(np.std(error)),
        "predicted_rms_sigma_m":float(np.sqrt(np.mean(sigma**2))),
        "normalized_second_moment":float(np.mean((error/sigma)**2)),
        "coverage95":coverage_result(error,sigma,.95,True)}

def paired(coarse,fine):
    assert coarse["settings"].keys()==fine["settings"].keys()
    for key in coarse["settings"]:
        if key!="integration_substeps": assert coarse["settings"][key]==fine["settings"][key],key
    for key in PHYSICAL_METADATA: assert coarse[key]==fine[key],key
    assert coarse["expected_checkpoint_epochs_s"]==fine["expected_checkpoint_epochs_s"]
    settings=coarse["settings"]
    expected=set(range(settings["first_seed"],settings["first_seed"]+settings["runs"]))
    maps=[]
    for report in (coarse,fine):
        assert report["requested_runs"]==report["completed_runs"]==settings["runs"]
        assert report["failed_runs"]==report["timing_rejections"]==0
        trials={trial["seed"]:trial for trial in report["trials"]}
        assert len(trials)==len(report["trials"]) and set(trials)==expected
        for trial in trials.values():
            assert trial["completed"] and trial["failure"] is None and trial["timing_rejections"]==0
            assert trial["completed_apertures"]==settings["duration_s"]*settings["imu_hz"]
            assert [p["epoch_s"] for p in trial["checkpoints"]]==report["expected_checkpoint_epochs_s"]
        maps.append(trials)
    seeds=sorted(expected)
    for seed in seeds:
        for key in ("streams","truth_refinement"):
            assert maps[0][seed][key]==maps[1][seed][key],(seed,key)
    rows,points=[],[]
    for index,epoch in enumerate(coarse["expected_checkpoint_epochs_s"]):
        errors,sigmas=[],[]
        for trials in maps:
            errors.append(np.array([trials[s]["checkpoints"][index]["navigation_error"][19] for s in seeds]))
            sigmas.append(np.sqrt([trials[s]["checkpoints"][index]["navigation_covariance"][19][19] for s in seeds]))
        for seed in seeds:
            a,b=(trials[seed]["checkpoints"][index] for trials in maps)
            assert a["navigation_truth"]==b["navigation_truth"] and a["motion_truth"]==b["motion_truth"]
        ec,ef=errors; sc,sf=sigmas
        assert all(np.all(np.isfinite(x)) for x in (ec,ef,sc,sf)) and np.all(sc>0) and np.all(sf>0)
        covered_c=np.abs(ec)<=norm.ppf(.975)*sc
        covered_f=np.abs(ef)<=norm.ppf(.975)*sf
        points.append({"epoch_s":epoch,"coarse":height_summary(ec,sc),"fine":height_summary(ef,sf),
            "fine_minus_coarse_error_m":mean_interval(ef-ec,True),
            "fine_minus_coarse_squared_error_m2":mean_interval(ef*ef-ec*ec,True),
            "maximum_error_change_in_fine_sigma":float(np.max(np.abs(ef-ec)/sf)),
            "maximum_sigma_relative_change":float(np.max(np.abs(sc/sf-1))),
            "coverage_coarse_only_seeds":[seeds[i] for i in np.flatnonzero(covered_c&~covered_f)],
            "coverage_fine_only_seeds":[seeds[i] for i in np.flatnonzero(~covered_c&covered_f)]})
        rows.extend({"q_j":settings["jerk_density_rad2_s5"],"seed":s,"epoch_s":epoch,
            "coarse_error_m":float(ec[i]),"fine_error_m":float(ef[i]),
            "coarse_sigma_m":float(sc[i]),"fine_sigma_m":float(sf[i]),
            "coarse_covered95":bool(covered_c[i]),"fine_covered95":bool(covered_f[i])}
            for i,s in enumerate(seeds))
    velocity=[]
    for trials in maps:
        values=[]
        for seed in seeds:
            moment=next(m for m in trials[seed]["innovation_moments"] if m["kind"]=="gnss_velocity")
            assert moment["count"]==2*settings["duration_s"]
            values.append(moment["mean_whitened"][2])
        values=np.array(values,dtype=float)
        assert np.all(np.isfinite(values))
        velocity.append(values)
    return {"q_j":settings["jerk_density_rad2_s5"],"independent_paired_seeds":len(seeds),
        "coarse_substeps":coarse["settings"]["integration_substeps"],
        "fine_substeps":fine["settings"]["integration_substeps"],"height_checkpoints":points,
        "gnss_velocity_whitened_component2_trace_mean":{
            "coarse":mean_interval(velocity[0],True),"fine":mean_interval(velocity[1],True),
            "fine_minus_coarse":mean_interval(velocity[1]-velocity[0],True),
            "maximum_absolute_per_seed_change":float(np.max(np.abs(velocity[1]-velocity[0]))) }},rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--coarse-substeps",type=int,default=8)
    parser.add_argument("--fine-substeps",type=int,default=32)
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh paired analysis directory")
    reports,provenance={},[]
    for path in sorted(args.root.glob("*/report.json")):
        raw=path.read_bytes(); report=json.loads(raw)
        settings=report["settings"]; key=settings["jerk_density_rad2_s5"],settings["integration_substeps"]
        assert key not in reports,"duplicate density/resolution"
        reports[key]=report
        provenance.append({"path":str(path.resolve()),"sha256":hashlib.sha256(raw).hexdigest()})
    cases,rows=[],[]
    for q in sorted({key[0] for key in reports}):
        summary,data=paired(reports[q,args.coarse_substeps],reports[q,args.fine_substeps])
        cases.append(summary); rows.extend(data)
    assert cases,"no paired populations"
    result={"scope":"Paired pointwise resolution sensitivity. No independent-time inference. Finer resolution is not asserted exact or converged; separate numerical gate remains required.",
        "input_reports":provenance,"cases":cases}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.output/"analysis_source.py").write_bytes(Path(__file__).read_bytes())
    write_csv(args.output/"height_pairs.csv",rows)
    print(json.dumps({"paired_cases":len(cases),"paired_height_records":len(rows),"output":str(args.output)}))

if __name__=="__main__":
    main()
