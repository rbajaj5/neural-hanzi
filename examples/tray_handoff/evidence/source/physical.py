"""Two anchored G1 humanoids and a freely dynamic tray with two payloads."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
MODEL_DIR = HERE / "models" / "unitree_g1"
HAND = {"left": np.array([.085, .003, 0.]), "right": np.array([.085, -.003, 0.])}
SIDES = ("left", "right")
ROBOTS = ("giver", "receiver")
TRAY_Z = .97


def ensure_assets():
    manifest_path = HERE / "model_manifest.json"
    if not manifest_path.exists():
        source = HERE.parents[2] / "humanoid-gardening-queues"
        manifest_path.write_bytes((source / "output" / "model_manifest.json").read_bytes())
    manifest = json.loads(manifest_path.read_text())
    for row in manifest["files"]:
        target = MODEL_DIR / row["path"]
        if not target.exists():
            cached = HERE.parents[2] / "humanoid-gardening-queues" / "models" / "unitree_g1" / row["path"]
            if not cached.exists():
                raise FileNotFoundError("Pinned G1 assets missing. See README for upstream revision.")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"G1 asset hash mismatch: {row['path']}")
    return manifest


def handles(robot, shift=0., high=0.):
    sign = -1 if robot == "giver" else 1
    return np.array([[sign*.23+shift, -sign*.18, TRAY_Z+.025+high],
                     [sign*.23+shift, sign*.18, TRAY_Z+.025+high]])


def model_xml():
    ensure_assets()
    original = ET.parse(MODEL_DIR / "g1.xml").getroot()
    root = ET.Element("mujoco", model="two_g1_tray_handoff")
    ET.SubElement(root, "compiler", angle="radian", meshdir=str(MODEL_DIR / "assets"))
    ET.SubElement(root, "option", timestep=str(CONFIG["physics_dt_s"]), integrator="implicitfast", iterations="50", solver="Newton")
    default = deepcopy(original.find("default"))
    default.find(".//default[@class='collision']/geom").set("contype", "0")
    default.find(".//default[@class='collision']/geom").set("conaffinity", "0")
    root.append(default)
    root.append(deepcopy(original.find("asset")))
    asset = root.find("asset")
    ET.SubElement(asset, "material", name="giver_color", rgba=".12 .48 .67 1")
    ET.SubElement(asset, "material", name="receiver_color", rgba=".22 .57 .38 1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1080")
    ET.SubElement(visual, "headlight", ambient=".40 .40 .40", diffuse=".65 .65 .65", specular=".08 .08 .08")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -2 4", dir="0 0 -1", diffuse=".7 .7 .7")
    ET.SubElement(world, "geom", name="floor", type="plane", size="5 5 .1", rgba=".91 .93 .92 1", friction=".7 .01 .001")
    actuators = ET.SubElement(root, "actuator")
    equality = ET.SubElement(root, "equality")
    for robot, x, quat in (("giver", -.58, "1 0 0 0"), ("receiver", .58, "0 0 0 1")):
        body = deepcopy(original.find("worldbody/body"))
        body.remove(body.find("freejoint"))
        body.set("pos", f"{x} 0 .79")
        body.set("quat", quat)
        for element in body.iter():
            if element.get("name"):
                element.set("name", f"{robot}_{element.get('name')}")
            if element.tag == "geom" and element.get("class") == "visual" and element.get("material") != "black":
                element.set("material", f"{robot}_color")
        for side in SIDES:
            wrist = body.find(f".//body[@name='{robot}_{side}_wrist_yaw_link']")
            ET.SubElement(wrist, "site", name=f"{robot}_{side}_grip", pos=" ".join(map(str, HAND[side])), size=".009", rgba="1 .65 .1 1", group="0")
            ET.SubElement(equality, "weld", name=f"{robot}_{side}_grasp", body1=f"{robot}_{side}_wrist_yaw_link", body2="tray", relpose="0 0 0 1 0 0 0", active="false", solref=".01 1", solimp=".95 .99 .001", torquescale=".10")
        world.append(body)
        for item in original.find("actuator"):
            item = deepcopy(item)
            item.set("name", f"{robot}_{item.get('name')}")
            item.set("joint", f"{robot}_{item.get('joint')}")
            actuators.append(item)
        ET.SubElement(world, "geom", type="cylinder", pos=f"{x} 0 .007", size=".24 .007", rgba=".76 .81 .81 1", contype="0", conaffinity="0")
    tray = ET.SubElement(world, "body", name="tray", pos=f"-.10 0 {TRAY_Z}")
    ET.SubElement(tray, "freejoint", name="tray_free")
    ET.SubElement(tray, "geom", name="tray_base", type="box", size=".235 .23 .012", mass=".65", rgba=".91 .60 .12 1", friction=".65 .01 .001")
    for side, x in (("giver", -.23), ("receiver", .23)):
        for hand, y in (("left", .18 if side == "giver" else -.18), ("right", -.18 if side == "giver" else .18)):
            ET.SubElement(tray, "site", name=f"tray_{side}_{hand}", pos=f"{x} {y} .025", size=".009", rgba=".85 .30 .13 1", group="0")
        ET.SubElement(tray, "geom", type="capsule", fromto=f"{x} -.20 .025 {x} .20 .025", size=".012", mass=".025", rgba=".18 .25 .27 1")
    for y in (-.225, .225):
        ET.SubElement(tray, "geom", type="box", pos=f"0 {y} .023", size=".22 .005 .025", mass=".025", rgba=".89 .53 .09 1")
    for i, (x, y) in enumerate(((-.06, -.06), (.06, .06))):
        item = ET.SubElement(world, "body", name=f"payload{i}", pos=f"{x-.10} {y} {TRAY_Z+.055}")
        ET.SubElement(item, "freejoint", name=f"payload{i}_free")
        ET.SubElement(item, "geom", type="box", size=".035 .035 .04", mass=".12", rgba=(".68 .25 .36 1" if i == 0 else ".27 .34 .64 1"), friction=".7 .01 .001")
    return ET.tostring(root, encoding="unicode")


def smooth(a, b, f):
    f = np.clip(f, 0., 1.)
    f = f*f*f*(10-15*f+6*f*f)
    return (1-f)*np.asarray(a)+f*np.asarray(b)


class Plan:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(model_xml())
        self.data = mujoco.MjData(self.model)
        original = ET.parse(MODEL_DIR / "g1.xml").find("keyframe/key")
        home = np.fromstring(original.get("ctrl"), sep=" ")
        self.data.qpos[:58] = np.tile(home, 2)
        self.data.ctrl[:] = self.data.qpos[:58]
        mujoco.mj_forward(self.model, self.data)
        self.home = self.data.qpos[:58].copy()
        self.hands = {r: [self.model.site(f"{r}_{s}_grip").id for s in SIDES] for r in ROBOTS}
        self.wrists = {r: [self.model.body(f"{r}_{s}_wrist_yaw_link").id for s in SIDES] for r in ROBOTS}
        self.rotations = {r: self.data.xmat[self.wrists[r]].reshape(2,3,3).copy() for r in ROBOTS}
        self.arms = {r: [i for i in range(self.model.nu) if self.model.actuator(i).name.startswith(tuple(f"{r}_{s}_{j}" for s in SIDES for j in ("shoulder", "elbow", "wrist")))] for r in ROBOTS}
        self.controls = {}
        self.ik_errors = {}
        for robot, specs in (("giver", {"start":(-.10,0), "center":(0,0), "retract":(-.15,.10)}),
                             ("receiver", {"ready":(.14,.04), "center":(0,0), "carry":(.10,.08), "miss":(0,.10)})):
            self.rotation_weight = 0.
            self.solve(robot, handles(robot))
            self.rotations[robot] = self.data.xmat[self.wrists[robot]].reshape(2,3,3).copy()
            self.rotation_weight = 2.
            for name, (shift, high) in specs.items():
                ctrl, error = self.solve(robot, handles(robot, shift, high))
                self.controls[f"{robot}_{name}"] = ctrl
                self.ik_errors[f"{robot}_{name}"] = error
        # Fix the ideal grip geometry at the nominal handoff pose, not at runtime.
        for robot in ROBOTS:
            self.data.qpos[:58] = self.controls[f"{robot}_center"]
            mujoco.mj_forward(self.model, self.data)
            for side, body in zip(SIDES, self.wrists[robot]):
                rotation = self.data.xmat[body].reshape(3,3)
                position = rotation.T @ (np.array([0.,0.,TRAY_Z])-self.data.xpos[body])
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, rotation.T.ravel())
                eq = self.model.equality(f"{robot}_{side}_grasp").id
                self.model.eq_data[eq, :3] = 0.
                self.model.eq_data[eq, 3:10] = np.r_[position, quat]
                self.model.eq_data[eq, 10] = .10
        self.initial = self.home.copy()
        for robot, phase in (("giver","start"),("receiver","ready")):
            self.initial[self.arms[robot]] = self.controls[f"{robot}_{phase}"][self.arms[robot]]
        self.data.qpos[:58] = self.initial
        self.data.ctrl[:] = self.initial
        self.data.eq_active[:] = [True,True,False,False]
        mujoco.mj_forward(self.model, self.data)

    def solve(self, robot, targets):
        variables = self.arms[robot]
        joints = self.model.actuator_trnid[variables,0]
        def residual(x):
            self.data.qpos[variables] = x
            mujoco.mj_kinematics(self.model, self.data)
            return np.r_[30*(self.data.site_xpos[self.hands[robot]]-targets).ravel(),
                         self.rotation_weight*(self.data.xmat[self.wrists[robot]].reshape(2,3,3)-self.rotations[robot]).ravel(),
                         .005*(x-self.home[variables])]
        fit = least_squares(residual, self.data.qpos[variables], bounds=(self.model.jnt_range[joints,0]+1e-5,self.model.jnt_range[joints,1]-1e-5), max_nfev=150, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        residual(fit.x)
        return self.data.qpos[:58].copy(), float(np.linalg.norm(self.data.site_xpos[self.hands[robot]]-targets,axis=1).max())

    def ctrl(self, robot, start, end, fraction):
        indices = self.arms[robot]
        return indices, smooth(self.controls[f"{robot}_{start}"][indices], self.controls[f"{robot}_{end}"][indices], fraction)


class CUDA:
    def __init__(self, plan, worlds):
        import warp as wp
        import mujoco_warp as mjw
        wp.config.kernel_cache_dir = str(HERE / ".warp-cache")
        wp.init()
        if not wp.get_cuda_devices():
            raise RuntimeError("CUDA required; no CPU integration fallback")
        self.wp, self.mjw, self.model = wp, mjw, plan.model
        with wp.ScopedDevice("cuda:0"):
            self.gm = mjw.put_model(plan.model)
            self.data = mjw.put_data(plan.model, plan.data, nworld=worlds, nconmax=128, njmax=1024)
            mjw.step(self.gm, self.data)
            wp.synchronize()
            self.data = mjw.put_data(plan.model, plan.data, nworld=worlds, nconmax=128, njmax=1024)
            with wp.ScopedCapture() as capture:
                for _ in range(round(CONFIG["control_dt_s"]/CONFIG["physics_dt_s"])):
                    mjw.step(self.gm, self.data)
            self.graph = capture.graph
        self.device = wp.get_device("cuda:0").name

    def step(self, ctrl, eq, forces):
        self.data.ctrl.assign(np.asarray(ctrl,dtype=np.float32))
        self.data.eq_active.assign(np.asarray(eq,dtype=bool))
        self.data.xfrc_applied.assign(np.asarray(forces,dtype=np.float32))
        self.wp.capture_launch(self.graph)
        if np.any(self.data.overflow.numpy()):
            raise RuntimeError("GPU contact/constraint overflow")
        q, v = self.data.qpos.numpy(), self.data.qvel.numpy()
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise RuntimeError("Nonfinite CUDA physical state")
        return q.copy(), v.copy()
