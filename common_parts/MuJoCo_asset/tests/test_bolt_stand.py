"""Bolt stand (bolt_stand.xml) with the bolts and the PiPER parallel gripper.

The gripper is the PiPER hand only (as in test_fast_grasp.py: link6 + two geared fingers on a wrist welded to a mocap
target; closing with a set force per finger, 20 N here, PiPER maximum 32 N).  Only the gripper acts on the bolts and the stand.

  1 drop      every bolt is let go 12 mm above its hole, 3 mm off-centre and leaning 6 deg -> it must slide into the pocket
              and end seated (centre within 0.6 mm of the hole axis, leaning < 1 deg)
  2 pick      the gripper takes a bolt by its head from above (fingers closing along the row, then across it) and lifts
              it 80 mm -> the bolt comes along, the stand stays where it is and the other bolts stay seated
  3 put back  the gripper brings the bolt back 3 mm off-centre, lowers its tip into the pocket and lets go -> seated again
  4 push      the closed gripper knocks a bolt head sideways and keeps pushing for 30 mm, from four sides -> the stand
              slides along without tipping (tilt < 2 deg, flat again afterwards) and the bolts are still seated

usage: python test_bolt_stand.py [roadster|airplane] [--video]   -> results/bolt_stand.json (+ videos/bolt_stand.mp4)
"""
import os, sys, json, time
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot

name = [a for a in sys.argv[1:] if not a.startswith("--")][0] if len([a for a in sys.argv[1:] if not a.startswith("--")]) else "roadster"
VIDEO = "--video" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.dirname(HERE)
ROOT = os.path.join(os.path.dirname(os.path.dirname(COMMON)), name, "MuJoCo_asset")
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
lib = __import__(name + "_lib")
INFO = json.load(open(os.path.join(COMMON, "bolt_stand_info.json")))
GRIP = os.path.join(HERE, "assets", "piper_gripper")
STAND_POS = np.array([0.0, 0.60, 0.0])                     # on the floor, away from the parts
RELEASE = 0.0275                                            # the bolt is let go this far above its seat: its tip is then 2 mm below the top face, inside the pocket
MOVE_MM = 0.5                                              # the (light, loose) stand may shift this much per pick or put-back
OFF = 0.003                                                # how far off-centre the bolts are dropped / brought back
GRIP_SPEED = 0.05                                          # finger setpoint speed [m/s per finger]
FORCE = 20.0                                               # squeeze force per finger [N]
SOLID = "--solid" in sys.argv                              # printed solid (PLA 1.24 g/cm3) instead of about 20 % infill
MAXF = 32.0                                                # N per finger (PiPER)


def build():
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "scene.xml"))
    stand = mujoco.MjSpec.from_file(os.path.join(COMMON, "bolt_stand.xml"))
    wb = spec.worldbody
    fr = wb.add_frame(pos=STAND_POS)
    if SOLID:
        b = stand.body("bolt_stand"); k = 1.24 / 0.45; b.mass *= k; b.inertia = [x * k for x in b.inertia]
    spec.attach(stand, prefix="stand/", frame=fr)
    for n in ("link6", "link7", "link8"):
        spec.add_mesh(name=f"g_{n}", file=os.path.join(GRIP, f"{n}.stl"))
    tgt = wb.add_body(name="wrist_target", mocap=True, pos=[0.3, 0.60, 0.5])
    palm = wb.add_body(name="wrist", pos=[0.3, 0.60, 0.5], gravcomp=1)
    palm.add_freejoint(name="wrist_free")
    palm.mass, palm.ipos, palm.inertia, palm.explicitinertial = 1.2, [0, 0, 0.03], [0.002, 0.002, 0.001], True
    palm.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="g_link6", quat=[0.707105, 0, 0, 0.707108], contype=0, conaffinity=0, group=2, density=0, rgba=[0.59, 0.59, 0.59, 1])
    palm.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, meshname="g_link6", quat=[0.707105, 0, 0, 0.707108], group=3, density=0)
    fingers = {"link7": ([1.89468e-08, 1.89469e-08, 0.707108, 0.707105], [0, 0, -1], [0, 0.035], -1, [-0.000277778, -0.0467673, -0.00921029]),
               "link8": ([1.89468e-08, -1.89469e-08, -0.707108, 0.707105], [0, 0, 1], [-0.035, 0], 1, [0.000277817, 0.0467674, -0.0092103])}
    for n, (q, ax, rg, s, com) in fingers.items():
        b = palm.add_body(name=n, pos=[0, 0, 0.13503], quat=q, gravcomp=1)
        b.add_joint(name="joint7" if n == "link7" else "joint8", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=rg, armature=0.005,
                    limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.002, 1], solimp_limit=[0.99, 0.999, 0.0005, 0.5, 2])
        b.mass, b.ipos, b.inertia, b.explicitinertial = 0.0264823, com, [0.001, 0.001, 0.001], True
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"g_{n}", contype=0, conaffinity=0, group=2, density=0, rgba=[0.59, 0.59, 0.59, 1])
        for k, (hx, py) in enumerate(((0.012, 0.015), (0.015, 0.045))):
            b.add_geom(name=f"{n}_pad_{'ab'[k]}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, 0.015, 0.0025], pos=[0, s * py, -0.0025], group=3, density=0,
                       friction=[1.0, 0.01, 0.0005], condim=4, priority=1, solref=[0.002, 1], solimp=[0.99, 0.999, 0.0005, 0.5, 2])   # hard pads: with MuJoCo's default
            # soft contact (solref 0.02) a 20 N pinch sank the pads 4.6 mm into the 5 g bolt
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="joint8", name2="joint7", objtype=mujoco.mjtObj.mjOBJ_JOINT, data=[0, -1, 0, 0, 0] + [0] * 7,
                      solref=[0.002, 1], solimp=[0.99, 0.999, 0.0005, 0.5, 2])
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="wrist_target", name2="wrist", objtype=mujoco.mjtObj.mjOBJ_BODY,
                      data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], solref=[0.004, 1], solimp=[0.99, 0.999, 0.0005, 0.5, 2])
    a = spec.add_actuator(name="grip_pos", target="joint7", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=2500, kv=10); a.forcelimited = True; a.forcerange = [-MAXF, MAXF]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    return spec.compile()


m = build()
BOLTS = list(lib.INFO["bolts"])
SB = m.body("stand/bolt_stand").id
HOLES = [m.site(f"stand/hole_{i + 1}").id for i in range(3)]
PADS = [m.geom(f"link{n}_pad_b").id for n in (7, 8)]
DOWN = Rot.from_euler("x", 180, degrees=True)              # gripper pointing down, fingers closing along world y
TOOL = 0.125                                               # tool point: on the gripper axis, 10 mm inside the finger tips
J7 = m.jnt_qposadr[m.joint("joint7").id]; ACT = m.actuator("grip_pos").id; MID = m.body_mocapid[m.body("wrist_target").id]; WB = m.body("wrist").id


class Sim:
    def __init__(self, frames=None):
        self.d = d = mujoco.MjData(m); self.S = lib.Sockets(m, d); self.frames = frames; self.k = 0; self.label = ""
        self.p = np.array([0.3, 0.60, 0.5]); self.R = DOWN; self.open = 0.07; self.warn = 0
        d.qpos[J7] = 0.035; d.qpos[m.jnt_qposadr[m.joint("joint8").id]] = -0.035; d.ctrl[ACT] = 0.035
        self._set(); mujoco.mj_forward(m, d)

    def _set(self):
        self.d.mocap_pos[MID] = self.p - self.R.apply([0, 0, TOOL]); q = self.R.as_quat(); self.d.mocap_quat[MID] = [q[3], q[0], q[1], q[2]]

    def step(self, n=1):
        for _ in range(n):
            self.S.update(self.d); mujoco.mj_step(m, self.d); self.k += 1
            if self.frames is not None and self.k % 40 == 0: self.frames(self)

    def move(self, p, T=1.0, yaw=None):
        """tool point to p (world) in T seconds, smoothly; yaw (deg) turns the closing direction from world y"""
        p0 = self.p.copy(); R1 = self.R if yaw is None else Rot.from_euler("z", yaw, degrees=True) * DOWN; n = int(T / m.opt.timestep)
        self.R = R1
        for i in range(n):
            u = (i + 1) / n; u = u * u * (3 - 2 * u); self.p = p0 + (np.asarray(p) - p0) * u; self._set(); self.step()

    def grip(self, opening, T=0.6, force=None):
        """open to `opening` [m]; with force [N per finger] close until that force instead.  The setpoint moves at
        GRIP_SPEED per finger (the real jaw is slow; a step command would slam the fingers shut at metres per second)."""
        m.actuator_forcerange[ACT] = [-2 * (force or MAXF), 2 * (force or MAXF)]          # one motor drives both fingers through the gear
        goal = -0.02 if force else opening / 2; c = float(self.d.ctrl[ACT]) if not force else float(self.d.qpos[J7])
        for _ in range(int(max(T, abs(goal - c) / GRIP_SPEED + 0.2) / m.opt.timestep)):
            c += np.clip(goal - c, -GRIP_SPEED * m.opt.timestep, GRIP_SPEED * m.opt.timestep); self.d.ctrl[ACT] = c; self.step()

    def hold(self, T): self.step(int(T / m.opt.timestep))

    # ---- measurements
    def stand(self): return self.d.xpos[SB].copy(), self.d.xmat[SB].reshape(3, 3).copy()

    def seat(self, bolt, hole):
        """(mm off the hole axis, mm above the seat, deg leaning) of a bolt relative to hole 0..2"""
        b = m.body(bolt).id; Rs = self.d.xmat[SB].reshape(3, 3); r = (self.d.xpos[b] - self.d.site_xpos[HOLES[hole]]) @ Rs
        tilt = np.degrees(np.arccos(np.clip(self.d.xmat[b].reshape(3, 3)[:, 2] @ Rs[:, 2], -1, 1)))
        return float(np.hypot(r[0], r[1]) * 1e3), float(r[2] * 1e3), float(tilt)

    def seated(self, bolt, hole):
        o, z, t = self.seat(bolt, hole); return bool(o < 0.6 and abs(z) < 0.5 and t < 1.0)

    def pinch(self):
        """normal force per finger [N], mean of the two fingers"""
        tot = 0.0; f = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if m.geom(c.geom1).name.startswith(("link7_pad", "link8_pad")) or m.geom(c.geom2).name.startswith(("link7_pad", "link8_pad")):
                mujoco.mj_contactForce(m, self.d, i, f); tot += abs(f[0])
        return tot / 2


def hole_xyz(s, h): return s.d.site_xpos[HOLES[h]].copy()


def run(frames=None):
    s = Sim(frames); d = s.d; out = {}; ok = True
    for i, b in enumerate(BOLTS): lib.hold(m, d, b, [0.6 + 0.05 * i, 0.9, 0.05], [1, 0, 0, 0])
    mujoco.mj_forward(m, d); s.hold(0.3)
    # 1 drop: 12 mm above the seat, 4 mm off, leaning 6 deg (each bolt in another direction)
    s.label = "1 drop the bolts in, 3 mm off and leaning 6 deg"; rows = []
    for i, b in enumerate(BOLTS):
        a = 2.1 * i + 0.4; R = Rot.from_rotvec(np.radians(6) * np.array([np.cos(a + 1.5), np.sin(a + 1.5), 0])); q = R.as_quat()
        lib.hold(m, d, b, hole_xyz(s, i) + [OFF * np.cos(a), OFF * np.sin(a), 0.012], [q[3], q[0], q[1], q[2]]); mujoco.mj_forward(m, d)
        d.qvel[m.body_dofadr[m.body(b).id]:m.body_dofadr[m.body(b).id] + 6] = 0
        s.hold(1.0); o, z, t = s.seat(b, i); rows.append({"bolt": b, "hole": i + 1, "off_axis_mm": round(o, 2), "above_seat_mm": round(z, 2), "lean_deg": round(t, 2), "ok": s.seated(b, i)})
    out["drop"] = rows; ok &= all(r["ok"] for r in rows)
    # 2 pick + 3 put back, with the fingers closing along the row (yaw 90) and across it (yaw 0)
    rows = []
    for hole, yaw in ((min(1, len(BOLTS) - 1), 90), (0, 0)):
        b = BOLTS[hole]; h = hole_xyz(s, hole); grasp = h + [0, 0, 0.014]; p0, _ = s.stand()          # finger tips 4 mm above the flange underside
        s.label = f"2 pick {b} by its head, fingers closing {'along' if yaw else 'across'} the row"
        s.grip(0.034, 0.3); s.move(grasp + [0, 0, 0.08], 1.0, yaw=yaw); s.move(grasp, 0.8); s.grip(0.0, 0.6, force=FORCE); f = s.pinch()
        s.move(grasp + [0, 0, 0.08], 0.8); s.hold(0.3)
        lifted = float((d.xpos[m.body(b).id][2] - h[2]) * 1e3); p1, R1 = s.stand()
        moved = float(np.linalg.norm(p1 - p0) * 1e3); others = all(s.seated(x, j) for j, x in enumerate(BOLTS) if x != b)
        s.label = f"3 put {b} back, 3 mm off-centre"
        off = np.array([OFF, 0, 0]) if yaw == 0 else np.array([0, OFF, 0])
        s.move(grasp + off + [0, 0, 0.05], 0.8); s.move(grasp + off + [0, 0, RELEASE], 0.6); s.grip(0.034, 0.5); s.move(grasp + off + [0, 0, 0.08], 0.8); s.hold(0.5)
        p2, _ = s.stand(); moved2 = float(np.linalg.norm(p2 - p1) * 1e3)
        o, z, t = s.seat(b, hole)
        r = {"bolt": b, "fingers_close": "along the row" if yaw else "across the row", "pinch_N": round(f, 1), "bolt_lifted_mm": round(lifted, 1), "stand_moved_by_the_pick_mm": round(moved, 2), "stand_moved_by_putting_back_mm": round(moved2, 2),
             "other_bolts_stay_seated": bool(others), "after_putting_back": {"off_axis_mm": round(o, 2), "above_seat_mm": round(z, 2), "lean_deg": round(t, 2)}}
        r["ok"] = bool(lifted > 70 and moved < MOVE_MM and moved2 < MOVE_MM and others and s.seated(b, hole)); rows.append(r)
    out["pick_and_put_back"] = rows; ok &= all(r["ok"] for r in rows)
    # 4 push: the closed gripper knocks a bolt head sideways and keeps pushing for 30 mm, from four sides
    rows = []; s.grip(0.0, 0.3)
    for nm, hole, u in (("towards the back (+y)", min(1, len(BOLTS) - 1), [0, 1, 0]), ("towards the front (-y)", min(1, len(BOLTS) - 1), [0, -1, 0]),
                        ("along the row (+x)", 0, [1, 0, 0]), ("along the row (-x)", len(BOLTS) - 1, [-1, 0, 0])):
        s.label = f"4 the closed gripper pushes a bolt head {nm}"; u = np.array(u, float); p0, R0 = s.stand(); h = hole_xyz(s, hole)
        a = h - u * 0.030 + [0, 0, 0.015]; yaw = 0 if abs(u[1]) > 0 else 90          # the closed pads, flat side first, 5 mm above the flange
        s.move(a + [0, 0, 0.08], 0.8, yaw=yaw); s.move(a, 0.6); tilt = 0.0; n = int(1.0 / m.opt.timestep); a0 = s.p.copy()
        for i in range(n):
            s.p = a0 + u * 0.030 * (i + 1) / n; s._set(); s.step(); tilt = max(tilt, float(np.degrees(np.arccos(np.clip(s.stand()[1][2, 2], -1, 1)))))
        s.move(s.p + [0, 0, 0.08], 0.6); s.hold(0.4); p1, R1 = s.stand()
        r = {"direction": nm, "pushed_bolt": BOLTS[hole], "stand_slid_mm": round(float(np.linalg.norm(p1 - p0) * 1e3), 1), "largest_tilt_deg": round(tilt, 2),
             "tilt_afterwards_deg": round(float(np.degrees(np.arccos(np.clip(R1[2, 2], -1, 1)))), 2), "bolts_seated_afterwards": bool(all(s.seated(b, i) for i, b in enumerate(BOLTS)))}
        r["ok"] = bool(tilt < 2.0 and r["tilt_afterwards_deg"] < 0.3 and r["bolts_seated_afterwards"]); rows.append(r)
    out["push"] = {"variant": "solid print" if SOLID else "20 % infill", "stand_with_bolts_g": round(float(m.body_subtreemass[SB] + sum(m.body_subtreemass[m.body(b).id] for b in BOLTS)) * 1e3, 1), "trials": rows}
    ok &= all(r["ok"] for r in rows)
    out["warnings"] = int(sum(w.number for w in d.warning)); ok &= out["warnings"] == 0
    out["pass"] = bool(ok); return out


shoot = None
if VIDEO:
    from render_util import VideoWriter, Overlay
    ren = mujoco.Renderer(m, 720, 1280); vw = VideoWriter(os.path.join(HERE, "videos", "bolt_stand.mp4"), fps=25); ov = Overlay()
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance, cam.azimuth, cam.elevation = 0.50, 62, -30

    def shoot(s):
        cam.lookat[:] = s.d.xpos[SB] + [0, 0.01, 0.05]; ren.update_scene(s.d, cam); vw.add(ov.draw(ren.render(), s.label, ["gripper: PiPER hand, 20 N per finger"], s.d.time))
t0 = time.time(); out = {"model": name, "stand": INFO, **run(shoot)}; out["wall_s"] = round(time.time() - t0, 1)
if VIDEO: vw.close()
os.makedirs(os.path.join(COMMON, "tests", "results"), exist_ok=True)
json.dump(out, open(os.path.join(COMMON, "tests", "results", f"bolt_stand_{name}{'_solid' * SOLID}.json"), "w"), indent=1, ensure_ascii=False)
for k in ("drop", "pick_and_put_back", "push"): print(k, json.dumps(out[k]))
print("PASS" if out["pass"] else "FAIL", "warnings", out["warnings"])
