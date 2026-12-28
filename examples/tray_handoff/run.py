"""Matched handoff experiments, with CUDA integration and retained state logs."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from physical import CONFIG, HERE, ROBOTS, SIDES, Plan, CUDA, smooth
from protocol import Handoff


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tape(seed):
    rng = np.random.default_rng(seed)
    return {"seed": seed, "command_delay_s": float(rng.uniform(.04, .12)),
            "receipt_delay_s": float(rng.uniform(.04, .12)),
            "force_n": rng.normal(0, .015, (round(CONFIG["duration_s"]/CONFIG["control_dt_s"]), 3)).tolist()}


class Episode:
    def __init__(self, profile, policy, inputs, plan):
        self.profile, self.policy, self.inputs, self.plan = profile, policy, inputs, plan
        self.coordinator = Handoff(policy, CONFIG["command_issue_s"], CONFIG["timeout_s"], CONFIG["abort_after_s"])
        self.command_at = CONFIG["command_issue_s"]+inputs["command_delay_s"]+(2.6 if profile == "late_grasp" else 0)
        self.receipt_delay = inputs["receipt_delay_s"]+(2.0 if profile == "late_receipt" else 0)
        self.data = mujoco.MjData(plan.model)
        self.eq = np.array([True,True,False,False])
        self.grasped_s = self.committed_s = self.complete_arrival = None
        self.streak = 0
        self.messages, self.events, self.frames = [], [], []
        self.started = False
        self.tray_q = int(plan.model.joint("tray_free").qposadr[0])
        self.tray_v = int(plan.model.joint("tray_free").dofadr[0])
        self.tray_body = plan.model.body("tray").id
        self.target_sites = [plan.model.site(f"tray_receiver_{s}").id for s in SIDES]
        self.payload_ids = [plan.model.body(f"payload{i}").id for i in range(2)]
        self.unsafe_release = False

    def step(self, k, qpos, qvel):
        t = round(k*CONFIG["control_dt_s"], 8)
        model, data, plan = self.plan.model, self.data, self.plan
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.eq_active[:] = self.eq
        # CPU state estimation/inverse-dynamics feedforward; integration stays on CUDA.
        mujoco.mj_forward(model, data)
        gaps = np.linalg.norm(data.site_xpos[plan.hands["receiver"]]-data.site_xpos[self.target_sites],axis=1)
        tray_position = data.xpos[self.tray_body].copy()
        tilt = float(np.degrees(np.arccos(np.clip(data.xmat[self.tray_body].reshape(3,3)[2,2],-1,1))))
        ctrl = plan.initial.copy()
        gi, gc = plan.ctrl("giver", "start", "center", (t-.4)/1.6)
        ctrl[gi] = gc
        ri = plan.arms["receiver"]
        ctrl[ri] = plan.controls["receiver_ready"][ri]
        if t >= self.command_at-1e-8:
            if not self.started:
                self.started = True
                self.events.append({"t":t, "event":"GRASP_COMMAND_DELIVERED", "task_id":"tray-001"})
            ri, rc = plan.ctrl("receiver", "ready", "miss" if self.profile == "failed_grasp" else "center", (t-self.command_at)/CONFIG["approach_s"])
            ctrl[ri] = rc
            if self.grasped_s is None and t >= self.command_at+CONFIG["approach_s"] and gaps.max() < CONFIG["grasp_gap_m"] and tray_position[2] > .85:
                self.eq[2:] = True
                self.grasped_s = t
                self.events.append({"t":t, "event":"RECEIVER_LATCHED", "max_gap_m":float(gaps.max())})
        stable = bool(self.eq[2:].all() and gaps.max()<CONFIG["confirmed_gap_m"] and tray_position[2]>.85 and np.linalg.norm(qvel[self.tray_v:self.tray_v+3])<.25 and tilt<12)
        self.streak = self.streak+1 if stable else 0
        if self.committed_s is None and self.streak*CONFIG["control_dt_s"] >= CONFIG["support_dwell_s"]:
            self.committed_s = t
            self.events.append({"t":t, "event":"SUPPORT_COMMITTED"})
            self.messages.append({"at":t+self.receipt_delay,"observed_s":t,"kind":"SUPPORT_COMMITTED","task_id":"tray-001"})
        for message in list(self.messages):
            if message["at"] <= t+1e-8:
                self.coordinator.receive(message,t)
                self.messages.remove(message)
        before = self.coordinator.released_s
        decision = self.coordinator.update(t)
        if self.coordinator.released_s is not None:
            if before is None:
                self.eq[:2] = False
                self.unsafe_release = not stable
                self.events.append({"t":t,"event":"GIVER_OPENED","receiver_stable":stable})
                self.complete_arrival = t+self.inputs["command_delay_s"]
            gi, gc = plan.ctrl("giver","center","retract",(t-self.coordinator.released_s-.1)/1.0)
            ctrl[gi] = gc
        if self.complete_arrival is not None and t>=self.complete_arrival and self.grasped_s is not None:
            ri, rc = plan.ctrl("receiver","center","carry",(t-self.complete_arrival)/1.5)
            ctrl[ri] = rc
        payload = data.xpos[self.payload_ids].copy()
        local = (payload-tray_position) @ data.xmat[self.tray_body].reshape(3,3)
        payload_retained = bool(np.all(np.abs(local[:,:2]) < [.235,.23]) and np.all((local[:,2]>.01)&(local[:,2]<.16)))
        row = {"t":t,"decision":decision,"tray_xyz":tray_position.tolist(),"tray_tilt_deg":tilt,
               "payload_xyz":payload.tolist(),"payload_retained":payload_retained,
               "drop":bool(tray_position[2]<CONFIG["drop_height_m"] or payload[:,2].min()<CONFIG["drop_height_m"]),
               "receiver_gap_m":float(gaps.max()),"giver_grip":bool(self.eq[:2].all()),
               "receiver_grip":bool(self.eq[2:].all()),"receiver_stable":stable,
               "receipt_received":self.coordinator.confirmed,"pending_receipts":len(self.messages),
               "command_delivered":self.started,"grasped_s":self.grasped_s,
               "release_s":self.coordinator.released_s,"task_id":"tray-001"}
        self.frames.append(row)
        ctrl += data.qfrc_bias[:model.nu] / model.actuator_gainprm[:,0]
        ctrl = np.clip(ctrl, model.actuator_ctrlrange[:,0], model.actuator_ctrlrange[:,1])
        return ctrl, self.eq.copy()

    def summary(self):
        last = self.frames[-1]
        return {"profile":self.profile,"policy":self.policy,"seed":self.inputs["seed"],"input_sha256":digest(self.inputs),
                "drop_episode":any(r["drop"] for r in self.frames),
                "completed_handoff":bool(self.coordinator.released_s is not None and last["receiver_grip"] and last["tray_xyz"][2]>.85 and last["payload_retained"] and not any(r["drop"] for r in self.frames)),
                "release_s":self.coordinator.released_s,"receiver_commit_s":self.committed_s,
                "unsupported_release":self.unsafe_release,"aborted":self.coordinator.aborted,
                "min_tray_height_m":min(r["tray_xyz"][2] for r in self.frames),
                "max_tilt_deg":max(r["tray_tilt_deg"] for r in self.frames),
                "final_payload_retained":last["payload_retained"],
                "retention_after_issue_s":min(CONFIG["duration_s"],self.coordinator.released_s if self.coordinator.released_s is not None else CONFIG["duration_s"])-CONFIG["command_issue_s"],
                "events":sorted(self.events+self.coordinator.events,key=lambda e:e["t"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds",type=int,default=CONFIG["seeds"])
    parser.add_argument("--seed-start",type=int,default=CONFIG["seed_start"])
    args = parser.parse_args()
    out = HERE/args.out
    out.mkdir(parents=True,exist_ok=False)
    (out/"source").mkdir()
    sources = {}
    for name in ("config.json","physical.py","protocol.py","run.py"):
        raw = (HERE/name).read_bytes()
        (out/"source"/name).write_bytes(raw)
        sources[name] = hashlib.sha256(raw).hexdigest()
    started = time.perf_counter()
    plan = Plan()
    if max(plan.ik_errors.values())>.005:
        raise RuntimeError(f"IK target error: {plan.ik_errors}")
    mujoco.mj_saveLastXML(str(out/"scene.xml"),plan.model)
    runs = [Episode(profile,policy,tape(seed),plan) for seed in range(args.seed_start,args.seed_start+args.seeds)
            for profile in CONFIG["profiles"] for policy in CONFIG["policies"]]
    (out/"inputs.json").write_text(json.dumps([tape(seed) for seed in range(args.seed_start,args.seed_start+args.seeds)],separators=(",",":")))
    gpu = CUDA(plan,len(runs))
    setup = time.perf_counter()-started
    q, v = gpu.data.qpos.numpy().copy(), gpu.data.qvel.numpy().copy()
    qs, vs, controls, eqs, torques = [], [], [], [], []
    started = time.perf_counter()
    for k in range(round(CONFIG["duration_s"]/CONFIG["control_dt_s"])+1):
        commands = [r.step(k,q[j],v[j]) for j,r in enumerate(runs)]
        ctrl, eq = map(np.stack,zip(*commands))
        qs.append(q.copy()); vs.append(v.copy()); controls.append(ctrl); eqs.append(eq)
        torques.append(gpu.data.actuator_force.numpy().copy())
        if k == round(CONFIG["duration_s"]/CONFIG["control_dt_s"]):
            break
        force = np.zeros((*gpu.data.xfrc_applied.shape,6),dtype=np.float32)
        force[:,plan.model.body("tray").id,:3] = [r.inputs["force_n"][k] for r in runs]
        q,v = gpu.step(ctrl,eq,force)
        if k%100 == 0:
            print(f"CUDA step {k}: {len(runs)} worlds; tray z range {q[:,58+2].min():.3f}..{q[:,58+2].max():.3f}",flush=True)
    gpu.wp.synchronize()
    wall = time.perf_counter()-started
    np.savez_compressed(out/"trajectories.npz",qpos=qs,qvel=vs,ctrl=controls,eq_active=eqs,actuator_force=torques)
    np.savez_compressed(out/"plan.npz",initial=plan.initial,**plan.controls)
    logs = [{"world":i,"profile":r.profile,"policy":r.policy,"seed":r.inputs["seed"],"frames":r.frames} for i,r in enumerate(runs)]
    (out/"frames.json.gz").write_bytes(gzip.compress(json.dumps(logs,separators=(",",":")).encode(),mtime=0))
    summary = {"config":{**CONFIG,"seeds":args.seeds,"seed_start":args.seed_start},"backend":"MuJoCo Warp CUDA","device":gpu.device,
        "setup_s":setup,"simulation_and_logging_s":wall,"worlds":len(runs),"ik_errors_m":plan.ik_errors,
        "nq":plan.model.nq,"nv":plan.model.nv,"nu":plan.model.nu,"total_model_mass_kg":float(plan.model.body_mass.sum()),
        "sources":sources,"trajectory_sha256":hashlib.sha256((out/"trajectories.npz").read_bytes()).hexdigest(),
        "overflow_flags":gpu.data.overflow.numpy().tolist(),
        "packages":{p:importlib.metadata.version(p) for p in ("mujoco","mujoco-warp","warp-lang","numpy","scipy")},
        "episodes":[r.summary() for r in runs]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps([{k:v for k,v in r.items() if k!='events'} for r in summary["episodes"]],indent=2))
    print(f"Setup {setup:.2f}s; GPU simulation + CPU coordination/logging {wall:.2f}s",flush=True)


if __name__ == "__main__":
    main()
