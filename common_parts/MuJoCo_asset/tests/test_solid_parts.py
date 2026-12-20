"""Are the parts solid to each other everywhere, not only where they are bolted together?
usage: python test_solid_parts.py airplane|roadster [--video]

One part is held still; another is dropped on it from 3 cm in a wrong place (shifted / turned away from the assembled
pose, or at random), left to settle for 1 s, and then pressed down with 10 N (at most 20 times its own weight, so that a 13 g part is not shot away).  Every 20 ms the real shapes are
compared: points of each part's visual mesh that lie inside the other part's visual mesh (ray parity on the mesh
triangles), and how deep.
  - once it has landed (from 1 s on, including the press) no point may be deeper than MAX_DEPTH_MM inside the other part
  - the part must not fall through: it ends above the lowest point of the part it was dropped on
  - no solver warnings
The depth during the impact itself (contacts are springs: about 4 mm per m/s) is reported but not judged.
-> <model>/MuJoCo_asset/tests/results/solid_parts.json
"""
import os, sys, json, time
import numpy as np, mujoco
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

name = [a for a in sys.argv[1:] if not a.startswith("--")][0] if len(sys.argv) > 1 else "roadster"
VIDEO = "--video" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), name, "MuJoCo_asset")
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
lib = __import__(name + "_lib")
m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "scene.xml"))
UNITS = ["chassis", "body", "seat", "trunk_lid"] if name == "roadster" else ["fuselage", "lower_wing", "upper_wing"]
BASE = UNITS[0]
ASM = lib.INFO["assembled_pose_in_%s_frame" % BASE]
MAX_DEPTH_MM = 1.5            # at rest and while pressed
MAX_HIT_MM = 5.0              # for an instant while a part thrown at 0.6 m/s is being stopped (soft contact: about 4 mm per m/s)
THROW = 0.6                   # m/s
RAYS = [np.array([0.36, 0.48, 0.80]), np.array([-0.60, 0.64, -0.48])]


class Shape:
    """Visual mesh of a part (the body and the bodies fixed / hinged to it): surface points and an inside test."""
    def __init__(self, unit, npts=700):
        root = m.body(unit).id; self.unit = unit
        bodies = [b for b in range(m.nbody) if b == root or self._under(b, root)]
        self.geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2]
        rng = np.random.default_rng(0); self.pts = []; self.tree = []; surf = []; area = []
        for g in self.geoms:                               # points spread evenly over the triangles (the scans have large flat triangles)
            i = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]; t = v[f]
            ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; area.append(ar.sum())
            n = int(np.clip(ar.sum() / 0.25e-6, 5000, 200000)); k = rng.choice(len(f), n, p=ar / ar.sum())      # about one per 0.25 mm2
            w = rng.random((n, 2)); w[w.sum(1) > 1] = 1 - w[w.sum(1) > 1]
            q = t[k, 0] + w[:, :1] * (t[k, 1] - t[k, 0]) + w[:, 1:] * (t[k, 2] - t[k, 0]); surf.append(q); self.tree.append(cKDTree(q))
        for q, a in zip(surf, area):
            self.pts.append(q[rng.choice(len(q), max(20, int(npts * a / sum(area))), replace=False)])

    @staticmethod
    def _under(b, root):
        while b > 0:
            b = m.body_parentid[b]
            if b == root: return True
        return False

    def world_points(self, d):
        return np.vstack([d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T for g, p in zip(self.geoms, self.pts)])

    def depth_inside(self, d, P):
        """for world points P: depth (m) below this part's surface, 0 where a point is outside."""
        out = np.zeros(len(P))
        lo = np.min([d.geom_xpos[g] - m.geom_rbound[g] for g in self.geoms], axis=0); hi = np.max([d.geom_xpos[g] + m.geom_rbound[g] for g in self.geoms], axis=0)
        gid = np.zeros(1, np.int32)
        for i in np.where(((P > lo) & (P < hi)).all(1))[0]:
            inside = True
            for ray in RAYS:                               # odd number of crossings along two directions
                p = P[i].copy(); n = 0
                for _ in range(40):
                    t = min((x for x in (mujoco.mj_rayMesh(m, d, g, p, ray) for g in self.geoms) if x >= 0), default=-1)
                    if t < 0: break
                    n += 1; p = p + ray * (t + 1e-7)
                if n % 2 == 0: inside = False; break
            if inside:
                out[i] = min(tr.query((P[i] - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3))[0] for g, tr in zip(self.geoms, self.tree))
        return out


SH = {u: Shape(u) for u in UNITS}


def pose_of(d, u):
    b = m.body(u).id; return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R).flatten()); return q


def run(label, A, B, place, frames=None, thrown=False):
    """B is held where the scene has it; A is put at place(d) -> (pos, R), dropped, then pressed down."""
    d = mujoco.MjData(m); S = lib.Sockets(m, d); mujoco.mj_forward(m, d)
    far = [u for u in UNITS if u not in (A, B)]
    for i, u in enumerate(far):                            # the parts that are not in this trial: out of the way
        lib.hold(m, d, u, [1.0 + 0.5 * i, 1.0, 0.3], [1, 0, 0, 0]); mujoco.mj_forward(m, d); h = lib.Hand(m, u); h.grab(d)
    hB = lib.Hand(m, B); hB.grab(d)
    p, R = place(d); lib.hold(m, d, A, p, quat(R)); mujoco.mj_forward(m, d)
    if thrown: d.qvel[m.body_dofadr[m.body(A).id]:m.body_dofadr[m.body(A).id] + 3] = place.vel
    a = m.body(A).id; worst = 0.0; impact = 0.0; t_w = 0.0; press = 0.0 if thrown else min(10.0, 20 * 9.81 * float(m.body_subtreemass[a]))
    for k in range(2600):
        if 1800 <= k < 2400: d.xfrc_applied[a, 2] = -press * min(1.0, (k - 1799) / 100)       # a hand pressing the misplaced part down
        if k == 2400: d.xfrc_applied[a, 2] = 0.0
        S.update(d); mujoco.mj_step(m, d)
        if k % 20 == 0:
            mujoco.mj_kinematics(m, d)
            dep = max(SH[B].depth_inside(d, SH[A].world_points(d)).max(), SH[A].depth_inside(d, SH[B].world_points(d)).max())
            if d.time < 1.0: impact = max(impact, dep)
            elif dep > worst: worst, t_w = dep, d.time
            if frames is not None and k % 40 == 0: frames(d)
    warn = int(sum(w.number for w in d.warning))
    held = thrown or bool(SH[A].world_points(d)[:, 2].mean() > SH[B].world_points(d)[:, 2].min())          # did not drop through
    row = {"case": label, "dropped": A, "onto": B, "deepest_point_inside_mm": round(worst * 1000, 2), "at_s": round(t_w, 2),
           "during_impact_mm": round(impact * 1000, 2), "press_N": round(press, 1), "stayed_on_top": held, "warnings": warn,
           "ok": bool(worst * 1000 <= MAX_DEPTH_MM and held and warn == 0 and (not thrown or impact * 1000 <= MAX_HIT_MM))}
    print(json.dumps(row), flush=True); return row


def above(A, B, dxy=(0, 0), R=np.eye(3), gap=0.03):
    """A turned by R (about its own middle), its middle over B's middle (+ dxy), its lowest point `gap` above B's top."""
    def place(d):
        pb = SH[B].world_points(d); pa0, Ra0 = pose_of(d, A); pa = SH[A].world_points(d)
        Rn = R @ Ra0; q = (pa - pa0) @ Ra0 @ Rn.T          # A's points relative to its origin, in the new orientation
        c = np.r_[pb[:, :2].mean(0) + dxy - (q[:, :2].min(0) + q[:, :2].max(0)) / 2, pb[:, 2].max() + gap - q[:, 2].min()]
        return c, Rn
    return place


def throw(A, B, az, R):
    """A turned by R, beside B in the direction az (deg), thrown at B's middle at THROW m/s (and up just enough to arrive level)."""
    def place(d):
        pb = SH[B].world_points(d); pa0, Ra0 = pose_of(d, A); pa = SH[A].world_points(d)
        Rn = R @ Ra0; q = (pa - pa0) @ Ra0 @ Rn.T; mid = (q.min(0) + q.max(0)) / 2; cb = (pb.min(0) + pb.max(0)) / 2
        u = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
        gap = 0.03; D = np.linalg.norm(q[:, :2] - mid[:2], axis=1).max() + np.linalg.norm(pb[:, :2] - cb[:2], axis=1).max() + gap
        z = max(cb[2] + 0.02 - mid[2], 0.01 - q[:, 2].min())
        place.vel = -u * THROW + np.array([0, 0, 9.81 * (2 * gap / THROW) / 2])
        return np.r_[cb[:2] + u[:2] * D - mid[:2], z], Rn
    return place


def assembled_shifted(A, shift, yaw=0.0, lift=0.06):
    """A in its assembled pose on the base, moved by `shift` (m, base frame), turned by yaw (deg) about the vertical through its middle, lifted."""
    def place(d):
        pb, Rb = pose_of(d, BASE); p, q = ASM[A]; Ra = np.zeros(9); mujoco.mju_quat2Mat(Ra, np.array(q, float)); Ra = Rb @ Ra.reshape(3, 3)
        pa = pb + Rb @ np.array(p); pa0, Ra0 = pose_of(d, A); c = pa + Ra @ Ra0.T @ (SH[A].world_points(d).mean(0) - pa0)   # A's middle there
        Ry = Rot.from_euler("z", yaw, degrees=True).as_matrix()
        return c + Ry @ (pa - c) + Rb @ np.array(shift) + np.array([0, 0, lift]), Ry @ Ra
    return place


cases = []
if name == "roadster":
    cases += [("body shifted 30 mm forward of its place", "body", "chassis", assembled_shifted("body", [0.03, 0, 0])),
              ("body turned 90 deg across the chassis", "body", "chassis", assembled_shifted("body", [0, 0, 0], 90)),
              ("body back to front", "body", "chassis", assembled_shifted("body", [0, 0, 0], 180)),
              ("seat on the front of the chassis", "seat", "chassis", assembled_shifted("seat", [0.09, 0, 0])),
              ("seat 12 mm beside its post", "seat", "chassis", assembled_shifted("seat", [0, 0.012, 0])),
              ("trunk lid on the middle of the chassis", "trunk_lid", "chassis", assembled_shifted("trunk_lid", [0.07, 0, 0])),
              ("seat on the bonnet of the body", "seat", "body", above("seat", "body", (0.07, 0))),
              ("trunk lid on the seat", "trunk_lid", "seat", above("trunk_lid", "seat"))]
else:
    cases += [("upper wing 60 mm behind its place", "upper_wing", "fuselage", assembled_shifted("upper_wing", [-0.06, 0, 0])),
              ("upper wing turned 90 deg along the fuselage", "upper_wing", "fuselage", assembled_shifted("upper_wing", [0, 0, 0], 90)),
              ("upper wing 15 mm beside its place", "upper_wing", "fuselage", assembled_shifted("upper_wing", [0, 0.015, 0])),
              ("lower wing (wheels up) on top of the fuselage", "lower_wing", "fuselage", above("lower_wing", "fuselage", R=Rot.from_euler("x", 180, degrees=True).as_matrix())),
              ("lower wing on the tail", "lower_wing", "fuselage", above("lower_wing", "fuselage", (-0.08, 0))),
              ("upper wing on the lower wing", "upper_wing", "lower_wing", above("upper_wing", "lower_wing")),
              ("fuselage on the upper wing", "fuselage", "upper_wing", above("fuselage", "upper_wing"))]
rng = np.random.default_rng(3)
for A in UNITS:                                            # every pair, at a random place and orientation
    for B in UNITS:
        if A == B: continue
        R = Rot.from_euler("zyx", [rng.uniform(-180, 180), rng.uniform(-25, 25), rng.uniform(-25, 25)], degrees=True).as_matrix()
        cases.append((f"random: {A} on {B}", A, B, above(A, B, rng.uniform(-0.03, 0.03, 2), R)))

thrown = set()
for i, az in enumerate(range(0, 360, 45)):                 # thrown at a held part from eight sides, each time turned differently
    A = UNITS[1:][i % (len(UNITS) - 1)]; B = BASE if i % 2 == 0 else [u for u in UNITS if u != A][(i // 2) % (len(UNITS) - 1)]
    R = Rot.from_euler("zyx", rng.uniform(-180, 180, 3), degrees=True).as_matrix()
    cases.append((f"thrown: {A} at {B} from {az} deg", A, B, throw(A, B, az, R))); thrown.add(cases[-1][0])
ONLY = [a.split("=")[1] for a in sys.argv if a.startswith("--only=")]
if ONLY: cases = [c for c in cases if ONLY[0] in c[0]]
shoot = None
if VIDEO:
    from render_util import VideoWriter, Overlay
    ren = mujoco.Renderer(m, 720, 1280); vw = VideoWriter(os.path.join(HERE, "videos", f"solid_parts_{name}.mp4"), fps=25); ov = Overlay()
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance, cam.azimuth, cam.elevation = 0.75, 130, -22

    def shoot(d, label, B):
        cam.lookat[:] = d.xpos[m.body(B).id] + [0, 0, 0.03]; ren.update_scene(d, cam)
        vw.add(ov.draw(ren.render(), label, ["thrown at %.1f m/s" % THROW if label.startswith("thrown") else "pressed down" if d.xfrc_applied.any() else "dropped from 3 cm"], d.time))
t0 = time.time(); rows = [run(l, A, B, pl, frames=(lambda d, l=l, B=B: shoot(d, l, B)) if shoot else None, thrown=l in thrown) for l, A, B, pl in cases]
if VIDEO: vw.close()
out = {"model": name, "limit_mm": MAX_DEPTH_MM, "limit_while_stopping_a_thrown_part_mm": MAX_HIT_MM, "throw_m_s": THROW, "cases": rows, "deepest_mm": max(r["deepest_point_inside_mm"] for r in rows),
       "passed": sum(r["ok"] for r in rows), "of": len(rows), "pass": all(r["ok"] for r in rows), "wall_s": round(time.time() - t0, 1)}
os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
if not ONLY: json.dump(out, open(os.path.join(ROOT, "tests", "results", "solid_parts.json"), "w"), indent=1, ensure_ascii=False)
print(f"{name}: {out['passed']}/{out['of']} passed, deepest point {out['deepest_mm']} mm inside another part")
sys.exit(0 if out["pass"] else 1)
