"""Runtime helpers for the roadster MuJoCo asset (same bolt-hole model as airplane_lib).

The three bolts (bolt_1..3) are free bodies.  Each threaded post of the chassis has a hidden "socket": a light carrier body on a
slide + hinge along the hole axis that carries the thread model (screw coupling, thread friction, flange/seat contact).

Socket:   update(d) once per step before mj_step.
          - empty hole: the carrier is parked; a free bolt that is pushed into the hole mouth (tip within
            capture tolerance, roughly aligned) is captured: a weld ties it to the carrier, after which it can only slide
            along and turn about the hole axis.
          - the screw coupling (slide = lead * hinge) switches on when the bolt reaches the first thread and is turned in
            the tightening direction, and off again when it is unscrewed past that point.
          - pulled out past the release distance, the bolt is let go and is a free body again.
Sockets:  all sockets of the model + the bolt collision bookkeeping (bolts ghost through the parts' collision shapes
          only inside a hole's entry funnel / while captured).
Hand:     mocap weld "hold_<body>" for scripted grasps of the parts and bolts.
"""
import numpy as np, mujoco, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
INFO = json.load(open(os.path.join(HERE, "roadster_threads.json")))
LEAD = INFO["screw_lead_m_per_rad"]
TIP = INFO["bolt_length_below_flange_m"]
CAP = INFO["capture"]
EQ = mujoco.mjtConstraint.mjCNSTR_EQUALITY


def _quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R).ravel()); return q


class Socket:
    def __init__(self, m, d, name, bolts, prefix=""):
        self.m, self.name, self.prefix = m, name, prefix
        info = INFO["sockets"][name]
        # how far off the bolt may be and still go in (from a collision analysis of the bolt and hole shapes)
        self.max_tilt = info.get("max_tilt_deg", CAP["max_tilt_deg"])
        self.max_off = info.get("max_tip_offset_m", CAP["max_tip_offset_m"])
        self.bid = m.body(prefix + name).id
        self.pid = m.body_parentid[self.bid]
        self.js = m.joint(f"{prefix}{name}_slide").id
        self.jh = m.joint(f"{prefix}{name}_hinge").id
        self.qs, self.qh = m.jnt_qposadr[self.js], m.jnt_qposadr[self.jh]
        self.vs, self.vh = m.jnt_dofadr[self.js], m.jnt_dofadr[self.jh]
        self.eq = m.equality(f"{prefix}{name}_thread").id
        self.stick_eq = m.equality(f"{prefix}{name}_stick").id
        self.park_eq = m.equality(f"{prefix}{name}_park").id
        self.grip_eq = m.equality(f"{prefix}{name}_grip").id
        self.L0 = float(m.tendon_length0[m.tendon(f"{prefix}{name}_helix").id])   # tendon equality is relative to qpos0
        self.geoms = {k: m.geom(f"{prefix}{name}_{k}").id for k in ("flange", "shank")}
        self.s_eng, self.s_cap, self.s_rel, self.s_park = (info[k] for k in ("s_engage_m", "s_capture_m", "s_release_m", "s_park_m"))
        self.range0 = np.array([-0.0005, m.jnt_range[self.js][1]])
        self.f0 = info["thread_friction_Nm"]                               # no-load thread friction (N m)
        self.mu_r = info.get("thread_friction_per_axial_load_m", 0.0)
        # seated frame (slide 0, hinge 0) in the parent body frame
        self.R0 = np.zeros(9); mujoco.mju_quat2Mat(self.R0, m.body_quat[self.bid]); self.R0 = self.R0.reshape(3, 3)
        self.p0 = m.body_pos[self.bid] - self.R0[:, 2] * m.qpos0[self.qs]
        self.bolts = bolts                # {name: body id}, shared
        self.bolt = None                  # captured bolt name
        self.engaged = False; self.stuck = False; self.axial = 0.0
        self.static_ratio = 1.2           # static / kinetic thread friction
        self.w_stick = 0.03               # rad/s: re-stick below this hinge speed
        self.cooldown = 0.0
        self._park(d)

    # ---- frames
    def frame(self, d):
        """Seated frame in the world: origin on the bearing face, +z out of the hole (towards the bolt head)."""
        Rp = d.xmat[self.pid].reshape(3, 3)
        return d.xpos[self.pid] + Rp @ self.p0, Rp @ self.R0

    def bolt_coords(self, d, bolt):
        """(s, lateral offset of the tip, tilt deg, twist) of a bolt relative to this hole."""
        o, R = self.frame(d); b = self.bolts[bolt]
        Rb = R.T @ d.xmat[b].reshape(3, 3); pb = R.T @ (d.xpos[b] - o)
        tip = pb - Rb[:, 2] * TIP
        tilt = np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))
        return pb[2], float(np.hypot(tip[0], tip[1])), float(tilt), float(np.arctan2(Rb[1, 0], Rb[0, 0])), float(np.hypot(pb[0], pb[1]))

    # ---- state changes
    def _park(self, d):
        m = self.m
        d.eq_active[self.grip_eq] = 0; d.eq_active[self.eq] = 0; d.eq_active[self.stick_eq] = 0
        d.eq_active[self.park_eq] = 1
        d.qpos[self.qs] = self.s_park; d.qvel[self.vs] = 0.0; d.qvel[self.vh] = 0.0
        m.jnt_range[self.js] = self.range0
        m.dof_frictionloss[self.vh] = self.f0
        self.bolt = None; self.engaged = False; self.stuck = False; self.axial = 0.0
        self._solid(False)

    def _solid(self, on):
        """The carrier's flange / shank geoms have their real size only while a bolt is in the hole; an empty socket's
        are shrunk to nothing so that parts pass through the parked carrier."""
        m = self.m
        for k, g in self.geoms.items():
            r, h = INFO["socket_geom_size_m"][k] if on else (1e-5, 1e-5)
            m.geom_size[g, :2] = r, h
            m.geom_rbound[g] = float(np.hypot(r, h))
            m.geom_aabb[g] = 0, 0, 0, r, r, h

    def capture(self, d, bolt, s=None, theta=None, engaged=None):
        """Tie a bolt to this hole.  With s/theta given the bolt is also placed there (s: m from seated)."""
        m = self.m; b = self.bolts[bolt]
        if s is None:
            s, _, _, theta, _ = self.bolt_coords(d, bolt)
            v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
            vp = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.pid, vp, 0)
            _, R = self.frame(d); z = R[:, 2]
            r = d.xpos[b] - d.xpos[self.pid]
            d.qvel[self.vs] = float(z @ (v[3:] - (vp[3:] + np.cross(vp[:3], r))))
            d.qvel[self.vh] = float(z @ (v[:3] - vp[:3]))
            place = False
        else:
            theta = 0.0 if theta is None else theta
            d.qvel[self.vs] = 0.0; d.qvel[self.vh] = 0.0; place = True
        d.qpos[self.qs], d.qpos[self.qh] = s, theta
        d.eq_active[self.park_eq] = 0
        m.eq_obj2id[self.grip_eq] = b
        m.eq_data[self.grip_eq, :] = 0; m.eq_data[self.grip_eq, 6] = 1.0; m.eq_data[self.grip_eq, 10] = 1.0
        d.eq_active[self.grip_eq] = 1
        self.bolt = bolt; self._solid(True)
        if place:
            mujoco.mj_kinematics(m, d)
            ja = m.body_jntadr[b]; qa, va = m.jnt_qposadr[ja], m.jnt_dofadr[ja]
            d.qpos[qa:qa + 3] = d.xpos[self.bid]; d.qpos[qa + 3:qa + 7] = d.xquat[self.bid]; d.qvel[va:va + 6] = 0
        if engaged is None:
            engaged = s <= self.s_eng + 1e-6
        self._engage(d, engaged)

    def release(self, d):
        self._park(d); self.cooldown = 0.3

    def _engage(self, d, on):
        m = self.m
        if on:
            m.eq_data[self.eq, 0] = d.qpos[self.qs] - LEAD * d.qpos[self.qh] - self.L0   # helix tendon length to hold
            m.jnt_range[self.js] = self.range0
        else:
            m.jnt_range[self.js] = [self.s_eng, self.range0[1]]                # rests on the first thread
            if self.stuck:
                self._stick(d, False)
        d.eq_active[self.eq] = 1 if on else 0
        self.engaged = on

    def _stick(self, d, on):
        if on:
            self.m.eq_data[self.stick_eq, 0] = d.qpos[self.qh]
        d.eq_active[self.stick_eq] = 1 if on else 0
        self.stuck = on

    def _eq_force(self, d, eq):
        n = d.nefc
        if not n: return 0.0
        sel = (d.efc_type[:n] == EQ) & (d.efc_id[:n] == eq)
        return float(np.abs(d.efc_force[:n][sel]).sum()) if sel.any() else 0.0

    # ---- per step
    def update(self, d, free_bolts=()):
        m = self.m
        self.cooldown = max(0.0, self.cooldown - m.opt.timestep)
        if self.bolt is None:
            d.qpos[self.qh] = 0.0
            if self.cooldown > 0: return
            for bolt in free_bolts:
                s, tip, tilt, _, _ = self.bolt_coords(d, bolt)
                if self.s_eng - 0.001 < s < self.s_cap and tip < self.max_off and tilt < self.max_tilt:
                    self.capture(d, bolt); break
            return
        s, w = d.qpos[self.qs], d.qvel[self.vh]
        self.axial = self._eq_force(d, self.eq) if self.engaged else 0.0
        tau_k = self.f0 + self.mu_r * self.axial                           # kinetic thread friction
        m.dof_frictionloss[self.vh] = tau_k
        # stick-slip: lock the thread while it is at rest; break away when the lock torque exceeds static friction
        if self.stuck:
            if self._eq_force(d, self.stick_eq) > self.static_ratio * tau_k or not self.engaged:
                self._stick(d, False)
        elif self.engaged and abs(w) < self.w_stick:
            self._stick(d, True)
        if not self.engaged:
            if s <= self.s_eng + 2e-4 and w < -0.05:           # sitting on the thread and turned clockwise
                self._engage(d, True)
            elif s > self.s_rel:                               # pulled out of the hole
                self.release(d)
        elif s > self.s_eng + 3e-4:                            # unscrewed past the first thread
            self._engage(d, False)

    @property
    def turns(self):
        return 0.0


class Sockets:
    """All sockets and bolts of one car.  Call update(d) once per step before mj_step."""
    def __init__(self, m, d, prefix=""):
        self.m = m; self.prefix = prefix
        self.bolts = {b: m.body(prefix + b).id for b in INFO["bolts"]}
        self.sockets = {s: Socket(m, d, s, self.bolts, prefix) for s in INFO["sockets"]}
        self.cgeoms = {b: [m.geom(f"{prefix}{b}_c_{k}").id for k in ("head", "flange", "shank")] for b in self.bolts}
        # what a free bolt collides with: bit 1 (floor, drill, bolts, part shells) + bit 512 (the hulls that cover the holes).  A constant, not read
        # from the model: update() switches these bits off in the model, and a second Sockets on the same model would read the switched-off value.
        self.aff = {g: 1 | 512 for gl in self.cgeoms.values() for g in gl}

    def __getitem__(self, k): return self.sockets[k]
    def __iter__(self): return iter(self.sockets.values())

    def where(self, bolt):
        for s in self.sockets.values():
            if s.bolt == bolt: return s
        return None

    def update(self, d):
        held = {s.bolt for s in self.sockets.values() if s.bolt}
        free = [b for b in self.bolts if b not in held]
        for s in self.sockets.values():
            s.update(d, free)
            if s.bolt in free: free.remove(s.bolt)
        # bolt collisions with the parts (shells and the hulls that cover the holes): off while captured; shank + flange off inside a hole's entry funnel
        for b, (gh, gf, gs) in self.cgeoms.items():
            st = 2
            if self.where(b) is not None: st = 0
            else:
                for s in self.sockets.values():
                    if s.bolt is not None: continue
                    sb, tip, tilt, _, lat = s.bolt_coords(d, b)
                    # a bolt lined up with the hole (within the limits) passes the hull that covers the hole; a bolt that
                    # is too tilted or too far off-centre keeps colliding and stays on top.  Just after a release the
                    # bolt is still inside the hole, so it is let out without the test.
                    if (s.s_eng - 0.002 < sb < TIP + CAP["funnel_height_m"] and tip < s.max_off and tilt < s.max_tilt) or \
                       (s.cooldown > 0 and sb < TIP + 0.005 and lat < CAP["funnel_radius_m"] and tilt < 30.0 and sb > s.s_eng - 0.002):
                        st = 1; break
            self.m.geom_conaffinity[gh] = self.aff[gh] if st == 2 else 0      # the head sinks into a recess of the seat / trunk lid
            self.m.geom_conaffinity[gf] = self.aff[gf] if st == 2 else 0
            self.m.geom_conaffinity[gs] = self.aff[gs] if st == 2 else 0

    def assemble(self, d, tight=True):
        """Put the body, seat, trunk lid and the three bolts into the assembled pose on the chassis (which stays where
        it is): bolt_1 -> rear post, bolt_2 -> middle post, bolt_3 -> front post.  tight=True: seated; False: resting
        on the first thread."""
        m = self.m; c = m.body(self.prefix + "chassis").id
        mujoco.mj_kinematics(m, d)
        Rc, pc = d.xmat[c].reshape(3, 3).copy(), d.xpos[c].copy()
        for u, (p, q) in INFO["assembled_pose_in_chassis_frame"].items():
            R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array(q)); R = Rc @ R.reshape(3, 3)
            hold(m, d, self.prefix + u, pc + Rc @ np.array(p), _quat(R))
        mujoco.mj_kinematics(m, d)
        for s, bolt in INFO["bolt_of_socket"].items():
            so = self.sockets[s]
            if so.bolt: so.release(d)
            so.cooldown = 0.0
            so.capture(d, bolt, s=0.0 if tight else so.s_eng, theta=0.0, engaged=tight)
        mujoco.mj_forward(m, d)


class Hand:
    """Mocap weld 'hold_<body>': grab() snaps the mocap to the body's current pose and activates the weld;
    move() sets the mocap target pose; release() deactivates it."""
    def __init__(self, m, part, prefix=""):
        self.m, self.part = m, part
        self.mid = m.body_mocapid[m.body(f"{prefix}mocap_{part}").id]
        self.bid = m.body(f"{prefix}{part}").id
        self.eq = m.equality(f"{prefix}hold_{part}").id

    def grab(self, d):
        mujoco.mj_kinematics(self.m, d)
        d.mocap_pos[self.mid], d.mocap_quat[self.mid] = d.xpos[self.bid], d.xquat[self.bid]
        d.eq_active[self.eq] = 1

    def move(self, d, pos, quat):
        d.mocap_pos[self.mid], d.mocap_quat[self.mid] = pos, quat

    def release(self, d):
        d.eq_active[self.eq] = 0


def free_adr(m, body):
    j = m.body(body).jntadr[0]
    return m.jnt_qposadr[j], m.jnt_dofadr[j]


def hold(m, d, body, pos, quat, vel=np.zeros(3), angvel=np.zeros(3)):
    """Kinematically set a free body's pose/velocity (world frame; angvel in world frame)."""
    qa, va = free_adr(m, body)
    d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] = pos, quat
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(quat, float)); R = R.reshape(3, 3)
    d.qvel[va:va + 3], d.qvel[va + 3:va + 6] = vel, R.T @ angvel   # free-joint angular velocity is in the body frame


def body_pose(m, d, body):
    b = m.body(body).id
    return d.xpos[b].copy(), d.xquat[b].copy()


def rel_pose(m, d, a, b):
    """Pose of body b in body a's frame: (pos m, rotation matrix)."""
    ia, ib = m.body(a).id, m.body(b).id
    Ra, Rb = d.xmat[ia].reshape(3, 3), d.xmat[ib].reshape(3, 3)
    return Ra.T @ (d.xpos[ib] - d.xpos[ia]), Ra.T @ Rb
