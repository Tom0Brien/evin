"""Evin's skills. Each one is a plain method that the web app, the watcher and scripts can call;
`SKILLS` lists the ones exposed on the dashboard (name -> argument hints).

All motions go through Robot, so the same skills run on the real arm and in MuJoCo.
"""
import time
import numpy as np
from . import kinematics as K
from .vision import Tags, average_poses, block_from_outline, find_objects

SKILLS = {
    "hello": {}, "home": {}, "survey": {},
    "pick_and_place": {"colour": ["red", "yellow", "teal", "green", "any"], "target": ["tray"]},
    "pick_at_pixel": {"u": "number", "v": "number", "target": ["tray", "hold"]},
    "press_switch": {"name": ["cooker"]},
    "tidy_up": {"target": ["tray"]},
    # manual control (used by the dashboard's jog panel and the 3D twin; no button of their own)
    "goto": {"q_deg": "list"}, "grip": {"opening": "number"},
}
LONG = 1.6       # a block this much longer than wide is taken across its short side
MANUAL = {"goto", "grip", "pick_at_pixel"}

class SkillError(RuntimeError):
    pass

class Skills:
    def __init__(self, robot, cfg, log=print):
        self.r, self.cfg, self.log = robot, cfg, log
        self.sc = cfg["skills"]
        self.tags = Tags(cfg["tags"]["dict"], cfg["tags"]["size_m"])
        self.holding = None
        self._looked = 0                 # which of the survey looks came last
        self._tag_look = {}              # tag id -> the look that saw it last time

    # ------------------------------------------------------------ small helpers
    def _mood(self, mood, seconds=None, look=None):
        if self.r.face:
            self.r.face.set(mood, seconds, look)

    def _pitch(self):
        return np.radians(self.sc["grasp_pitch_deg"])

    def _go_above(self, p, h, twist=0.0):
        """Joint move to a safe height over p, then straight down to h above it (beak pointing down)."""
        above = np.array(p) + [0, 0, h]
        high = np.array(p) + [0, 0, max(h, self.sc["safe_height_m"])]
        for target in (high, above):
            try:
                q = K.ik(target, self._pitch(), twist=twist)
            except ValueError:
                q = K.ik_best(target, twist=twist)
            if target is high:
                self.r.arm_to(q, speed=np.radians(45) if self.holding else None)   # carry gently
            else:
                try:
                    self.r.move_line(high, above, self._pitch(), speed_m_s=0.05, twist=twist)
                except ValueError:
                    self.r.arm_to(q)
        return above

    def _vertical(self, p0, p1, twist=0.0):
        pitch = self._pitch()
        try:
            self.r.move_line(p0, p1, pitch, speed_m_s=0.025, twist=twist)
        except ValueError:
            # fall back to the best pitch that reaches the lower point
            q = K.ik_best(p1, twist=twist); self.r.arm_to(q, settle=0.2)

    # ------------------------------------------------------------ looking
    def home(self):
        self._mood("idle"); self.r.home(); return {"ok": True}

    def _look_poses(self):
        base = np.array(self.sc["survey_pose_deg"], float)
        return [np.radians(base + np.eye(len(base))[0] * yaw) for yaw in self.sc.get("survey_yaws_deg") or [0]]

    def _look(self, i):
        """Head up high, looking down at one part of the desk."""
        self.r.arm_to(self._look_poses()[i], settle=0.5)
        self._looked = i

    def _at_look(self):
        """Is the arm still where the last look was taken?"""
        n = 5                                        # the bill doesn't matter
        return bool(np.abs(self.r.commanded()[:n] - self._look_poses()[self._looked][:n]).max() < np.radians(1))

    def survey(self):
        """Look at the desk. Each further call, while already looking, turns to the next part of it."""
        self._look((self._looked + 1) % len(self._look_poses()) if self._at_look() else 0)
        return {"ok": True}

    def see_objects(self, colours=None):
        """Objects on the desk as world coordinates, put together from every look."""
        out, looks = [], list(range(len(self._look_poses())))
        if self._looked in looks and self._at_look():            # start where the head already is
            looks.remove(self._looked); looks.insert(0, self._looked)
        for i in looks:
            self._look(i)
            for o in self._see_here(colours):
                # two looks overlap: keep the view of a block that is nearer the middle of its picture
                twin = next((p for p in out if p["colour"] == o["colour"] and
                             np.hypot(p["xyz"][0] - o["xyz"][0], p["xyz"][1] - o["xyz"][1]) < 0.015), None)
                if twin is None:
                    out.append(o)
                elif o["off_centre"] < twin["off_centre"]:
                    out[out.index(twin)] = o
        return sorted(out, key=lambda o: o["off_centre"])

    def _see_here(self, colours=None):
        """Objects in the picture from where the head is now."""
        Km, _ = self.r.intrinsics()
        img = self.r.frame()
        q = self.r.joints()
        out = []
        cam, h = K.camera_pose(q)[:3, 3], self.sc["object_height_m"]
        for o in find_objects(img, colours):
            foot = [K.pixel_to_desk(u, v, q, Km) for u, v in o.pop("outline")]
            fit = None if any(p is None for p in foot) else block_from_outline(foot, cam, h)
            if fit is None:
                continue
            (x, y), yaw, a, b = fit
            long = max(a, b) > LONG * min(a, b)
            if long and a > b:                  # a long block has to be taken across its short side
                yaw += 90
            out.append({**o, "look": self._looked, "off_centre": round(float(np.hypot(o["u"] - Km[0, 2], o["v"] - Km[1, 2]))), "xyz": [round(float(x), 4), round(float(y), 4), h / 2], "yaw_deg": round(yaw % (180 if long else 90), 1),
                        "long": bool(long), "size_mm": [round(1000 * v) for v in sorted((a, b))]})
        return out

    def locate_tag(self, tag_id, frames=6):
        Km, dist = self.r.intrinsics()
        Ts = []
        for _ in range(frames * 3):
            T = self.tags.detect(self.r.frame(), Km, dist).get(tag_id)
            if T is not None:
                Ts.append(self.r.camera_pose() @ T)
                if len(Ts) >= frames:
                    break
            self.r.sleep(0.05)
        if len(Ts) < 2:
            raise SkillError(f"tag {tag_id} not visible")
        return average_poses(Ts)

    def find_tag(self, tag_id):
        """Look over the desk until the tag shows, starting where it was last time."""
        n = len(self._look_poses()); first = self._tag_look.get(tag_id, 0)
        for i in [first] + [k for k in range(n) if k != first]:
            self._look(i)
            try:
                T = self.locate_tag(tag_id)
            except SkillError:
                continue
            self._tag_look[tag_id] = i
            return T
        raise SkillError(f"tag {tag_id} not visible from any look")

    def slot_point(self, name, p, slot):
        """Slot `slot` of a place target centred at p: 0, -1, +1, -2, ... x slot_m, across the reach."""
        t = self.cfg["targets"].get(name, {})
        if not slot or not t.get("slot_m"):
            return p
        k = (slot + 1) // 2 * (-1 if slot % 2 else 1)
        side = np.array([-p[1], p[0], 0.0]) / max(np.hypot(p[0], p[1]), 1e-6)
        return p + k * t["slot_m"] * side

    def target_point(self, name, slot=0):
        t = self.cfg["targets"].get(name)
        if not t:
            raise SkillError(f"unknown place target '{name}'")
        if t.get("tag") is None:
            p = np.array(t["xyz"], float)
        else:
            T = self.find_tag(t["tag"])
            p = (T @ np.append(t["offset"], 1))[:3]
        return self.slot_point(name, p, slot)

    # ------------------------------------------------------------ manipulation
    def pick(self, p, yaw_deg=None, long=False):
        """yaw_deg, long: how the block lies (see_objects reports it); the head twists to line the bill up."""
        p = np.array(p, float)
        z = self.sc["grasp_z_m"]
        g = np.array([p[0], p[1], z])
        twist = 0.0 if yaw_deg is None else K.twist_for(g, yaw_deg, 180.0 if long else 90.0)
        self._mood("focus")
        above = self._go_above(g, self.sc["approach_m"], twist)
        self.r.gripper(1.0)
        self._vertical(above, g, twist)
        self.r.gripper(0.0)
        self._vertical(g, above, twist)
        self.holding = p.tolist()
        return {"ok": True}

    def place(self, p):
        p = np.array(p, float)
        g = np.array([p[0], p[1], self.sc["grasp_z_m"] + self.sc["place_lift_m"]])
        above = self._go_above(g, self.sc["approach_m"])
        self._vertical(above, g)
        self.r.gripper(1.0)
        # slide the upper bill off the block before lifting, so a block wedged in its groove stays put
        out = np.array([p[0], p[1], 0.0]) / max(np.hypot(p[0], p[1]), 1e-6)
        g2 = g + 0.006 * out
        try:
            self.r.move_line(g, g2, self._pitch(), speed_m_s=0.02)
            self._vertical(g2, g2 + [0, 0, self.sc["approach_m"]])
        except ValueError:
            self._vertical(g, above)
        self.r.gripper(0.3)
        self.holding = None
        return {"ok": True}

    def pick_and_place(self, colour="any", target="tray", tries=None, slot=0):
        """tries: {colour: failed attempts so far} - tidy_up passes it so a stubborn block waits its turn."""
        dest = self.target_point(target)
        centre, dest = dest, self.slot_point(target, dest, slot)
        objs = self.see_objects(None if colour in (None, "any") else [colour])
        # don't pick things that are already in the target; least-tried first
        objs = [o for o in objs if np.linalg.norm(np.array(o["xyz"][:2]) - centre[:2]) > self.sc["target_radius_m"]]
        if tries:
            objs = [o for o in objs if tries.get(o["colour"], 0) < 3]
            objs.sort(key=lambda o: tries.get(o["colour"], 0))
        if not objs:
            self._mood("sad", 3)
            raise SkillError(f"no {colour} object found")
        o = objs[0]
        self.log(f"picking {o['colour']} object at {np.round(np.array(o['xyz'])*1000)} mm")
        self._mood("look", look=[0, 0.5])
        self.pick(o["xyz"], o.get("yaw_deg"), o.get("long", False))
        self.place(dest)
        # check: go look again and see whether it's at the target now
        after = self.see_objects([o["colour"]])
        ok = any(np.linalg.norm(np.array(a["xyz"][:2]) - dest[:2]) < self.sc["target_radius_m"] for a in after)
        self._mood("happy" if ok else "sad", 3)
        return {"ok": ok, "object": o["colour"], "from": o["xyz"], "to": dest.round(4).tolist()}

    def pick_at_pixel(self, u, v, target="tray"):
        """Pick whatever is under pixel (u, v) of the picture from the last look (dashboard click-to-pick)."""
        if not self._at_look():
            self._look(self._looked)
        Km, _ = self.r.intrinsics()
        p = K.pixel_to_desk(float(u), float(v), self.r.joints(), Km, z_plane=self.sc["object_height_m"])
        if p is None:
            raise SkillError("that pixel doesn't look at the desk")
        near = min(self._see_here(), key=lambda o: np.linalg.norm(np.array(o["xyz"][:2]) - p[:2]), default=None)
        if near and np.linalg.norm(np.array(near["xyz"][:2]) - p[:2]) < 0.025:      # a block we recognise: use its middle and turn
            self.pick(near["xyz"], near.get("yaw_deg"), near.get("long", False))
        else:
            self.pick(p)
        if target == "hold":
            self.survey()
            return {"ok": True, "holding": True}
        dest = self.target_point(target)
        self.place(dest)
        self._mood("happy", 3)
        return {"ok": True, "to": dest.round(4).tolist()}

    def tidy_up(self, target="tray", max_items=9):
        n, placed, tries = 0, 0, {}
        for _ in range(max_items):
            try:
                r = self.pick_and_place("any", target, tries, slot=placed)
            except SkillError:
                break
            placed += 1                       # next block gets the next slot even if this one missed it
            if r["ok"]:
                n += 1
            else:
                tries[r["object"]] = tries.get(r["object"], 0) + 1
        self.home()
        self._mood("love" if n else "sleepy", 4)
        return {"ok": True, "moved": n}

    # ------------------------------------------------------------ switches (generalised rice-cooker press)
    def press_switch(self, name="cooker", extra_depth=0.0):
        s = self.cfg["switches"].get(name)
        if not s or s.get("offset") is None:
            raise SkillError(f"switch '{name}' has not been taught yet")
        self.r.arm_to(np.radians(s["observe_pose_deg"]), settle=0.5)
        T = self.locate_tag(s["tag"])
        P = (T @ np.append(s["offset"], 1))[:3]
        A = P + [0, 0, s["approach_m"]]
        D = P - [0, 0, s["depth_m"] + extra_depth]
        # the taught bill angle, or the nearest steeper one the joints can actually reach (above and at the switch)
        pitch = None
        for pd in np.arange(s.get("pitch_deg", -90), -90.1, -5):
            try:
                for p in (A, D, P):
                    K.ik(p, np.radians(pd), tool=K.PRESS)
                pitch = np.radians(pd); break
            except ValueError:
                pass
        if pitch is None:
            raise SkillError(f"switch '{name}' is out of reach")
        self.log(f"switch '{name}' at {np.round(P*1000,1)} mm")
        self._mood("focus")
        self.r.gripper(s.get("gripper", 1.0))                 # beak open: the rigid upper bill does the pressing
        self.r.arm_to(K.ik(A, pitch, tool=K.PRESS))
        self.r.move_line(A, D, pitch, speed_m_s=0.02, tool=K.PRESS)
        self.r.sleep(0.4)
        self.r.move_line(D, A, pitch, speed_m_s=0.04, tool=K.PRESS)
        self.r.arm_to(np.radians(s["observe_pose_deg"]), settle=0.5)
        self._mood("happy", 2)
        return {"ok": True}

    def teach_switch(self, name, T_world_tag=None):
        """Call with the tip of the upper bill (beak open) resting on the switch (unpressed)."""
        s = self.cfg["switches"][name]
        T = T_world_tag if T_world_tag is not None else self.locate_tag(s["tag"])
        off = (np.linalg.inv(T) @ np.append(self.r.tcp(K.PRESS), 1))[:3]
        s["offset"] = off.round(5).tolist()
        return off

    def teach_target(self, name, T_world_tag):
        t = self.cfg["targets"][name]
        t["offset"] = (np.linalg.inv(T_world_tag) @ np.append(self.r.tcp(), 1))[:3].round(5).tolist()

    # ------------------------------------------------------------ manual
    def goto(self, q_deg):
        q = np.radians(np.asarray(q_deg, float))
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise SkillError("goto needs 6 finite joint angles in degrees")
        self.r.move_joints(self.r.clamp(q))
        return {"ok": True, "q_deg": np.degrees(self.r.commanded()).round(1).tolist()}

    def grip(self, opening):
        self.r.gripper(float(opening))
        return {"ok": True}

    # ------------------------------------------------------------ cute
    def hello(self):
        self._mood("happy", 4)
        q = self.r.commanded()
        up = np.radians([0, 105, -75, -20, 0, 0]); up[-1] = q[-1]
        self.r.move_joints(up)
        for a in (22, -22, 22, -22, 0):                     # tilts its head from side to side
            w = up.copy(); w[4] = np.radians(a); w[0] = np.radians(-a * 0.3)
            self.r.move_joints(w, speed=np.radians(120), settle=0.05)
        self.r.gripper(1.0); self.r.gripper(0.2)
        return {"ok": True}

    def run(self, skill, **args):
        if skill not in SKILLS:
            raise SkillError(f"unknown skill {skill}")
        t0 = time.time()
        res = getattr(self, skill)(**args)
        res["seconds"] = round(time.time() - t0, 1)
        return res
