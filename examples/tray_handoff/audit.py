"""Recompute episode outcomes from the retained CUDA states, not movie labels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from physical import HERE
from run import digest


def audit(folder):
    summary = json.loads((folder/"summary.json").read_text())
    log = json.loads(gzip.decompress((folder/"frames.json.gz").read_bytes()))
    inputs = json.loads((folder/"inputs.json").read_text())
    with np.load(folder/"trajectories.npz") as archive:
        states = {name:archive[name] for name in archive.files}
    model = mujoco.MjModel.from_xml_path(str(folder/"scene.xml"))
    data = mujoco.MjData(model)
    assert hashlib.sha256((folder/"trajectories.npz").read_bytes()).hexdigest() == summary["trajectory_sha256"]
    assert all(hashlib.sha256((folder/"source"/n).read_bytes()).hexdigest()==h for n,h in summary["sources"].items())
    assert all(np.isfinite(value).all() for value in states.values())
    assert states["qpos"].shape == (501,summary["worlds"],model.nq)
    assert not any(summary["overflow_flags"])
    tray = model.body("tray").id
    payloads = [model.body(f"payload{i}").id for i in range(2)]
    max_position_error = max_quat_error = max_time_error = 0.
    for j,(episode,rows) in enumerate(zip(summary["episodes"],log,strict=True)):
        assert episode["input_sha256"] == digest(next(i for i in inputs if i["seed"]==episode["seed"]))
        drops = []
        retained = False
        for k,row in enumerate(rows["frames"]):
            data.qpos[:] = states["qpos"][k,j]
            mujoco.mj_kinematics(model,data)
            position = data.xpos[tray]
            max_position_error = max(max_position_error,float(np.max(np.abs(position-row["tray_xyz"]))))
            max_time_error = max(max_time_error,abs(row["t"]-k*summary["config"]["control_dt_s"]))
            local = (data.xpos[payloads]-position) @ data.xmat[tray].reshape(3,3)
            retained = bool(np.all(np.abs(local[:,:2])<[.235,.23]) and np.all((local[:,2]>.01)&(local[:,2]<.16)))
            drop = bool(position[2]<.65 or data.xpos[payloads,2].min()<.65)
            assert drop == row["drop"] and retained == row["payload_retained"]
            drops.append(drop)
            for name in ("tray_free","payload0_free","payload1_free"):
                address = model.joint(name).qposadr[0]
                max_quat_error = max(max_quat_error,abs(float(np.linalg.norm(data.qpos[address+3:address+7]))-1))
            if episode["policy"] == "queue_aware" and not row["giver_grip"]:
                assert row["receipt_received"] and row["receiver_grip"]
        completed = bool(episode["release_s"] is not None and states["eq_active"][-1,j,2:].all() and data.xpos[tray,2]>.85 and retained and not any(drops))
        assert any(drops)==episode["drop_episode"] and completed==episode["completed_handoff"]
        if episode["policy"]=="queue_aware" and episode["release_s"] is not None:
            receipt = next(e for e in episode["events"] if e["event"]=="SUPPORT_RECEIPT")
            assert episode["receiver_commit_s"] <= receipt["t"] <= episode["release_s"]
    assert max_position_error < 1e-7 and max_quat_error < 1e-5 and max_time_error < 1e-8
    results = []
    for profile in summary["config"]["profiles"]:
        for policy in summary["config"]["policies"]:
            rows = [r for r in summary["episodes"] if r["profile"]==profile and r["policy"]==policy]
            results.append({"profile":profile,"policy":policy,"n":len(rows),
                "drops":sum(r["drop_episode"] for r in rows),"completed":sum(r["completed_handoff"] for r in rows),
                "aborts":sum(r["aborted"] for r in rows),
                "mean_giver_retention_after_issue_s":float(np.mean([r["retention_after_issue_s"] for r in rows]))})
    same_seed = []
    for seed in sorted({r["seed"] for r in summary["episodes"]}):
        indexes = [j for j,r in enumerate(summary["episodes"]) if r["seed"]==seed and r["profile"]=="timely"]
        error = float(np.max(np.abs(states["qpos"][:,indexes[0]]-states["qpos"][:,indexes[1]])))
        difference = np.abs(states["qpos"][:,indexes[0]]-states["qpos"][:,indexes[1]])
        joint_error = float(difference[:,:58].max())
        translation_error = float(difference[:,[58,59,60,65,66,67,72,73,74]].max())
        # Matching means identical inputs and protocol outcomes, not bitwise
        # floating-point contacts. Report numerical divergence in physical units.
        assert summary["episodes"][indexes[0]]["release_s"]==summary["episodes"][indexes[1]]["release_s"]
        same_seed.append({"seed":seed,"timely_arm_max_qpos_difference":error,
                          "max_joint_difference_rad":joint_error,"max_body_translation_difference_m":translation_error})
    output = {"passed":True,"worlds":summary["worlds"],"logged_states_checked":int(np.prod(states["qpos"].shape[:2])),
        "source_and_input_hashes_verified":True,"outcomes_recomputed_from_qpos":True,
        "max_position_error_m":max_position_error,"max_free_quaternion_norm_error":max_quat_error,
        "matched_timely_checks":same_seed,"results":results,
        "scope":"Synthetic anchored-base, ideal-grip pilot. Four modest random perturbations per condition, not a reliability estimate."}
    (folder/"audit.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--run",default="evidence")
    audit(HERE/p.parse_args().run)
