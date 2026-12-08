"""Vision-guided switch press.

1. Move to the observe pose and average the ArUco tag pose over a few frames.
2. Lever point = tag pose x taught offset (so it still works if the cooker gets nudged).
3. IK approach from above, push straight down, hold, lift.
4. Back to observe and ask the classifier whether the cooker is ON. Retry a bit deeper if not.
"""
import time
import numpy as np
from . import kinematics as K
from .vision import average_poses

class PressError(RuntimeError):
    pass

class PressController:
    def __init__(self, robot, cfg, locator, classifier, log=print):
        self.r, self.cfg, self.loc, self.clf, self.log = robot, cfg, locator, classifier, log
        self.pc = cfg["press"]
        self.last_marker = None

    # ---------------------------------------------------------------- sensing
    def observe(self):
        self.r.move_joints(np.radians(self.pc["observe_pose_deg"]), settle=0.6)

    def locate_marker(self, frames=8, timeout=5.0):
        Kmat, dist = self.r.intrinsics()
        Ts, t0 = [], time.time()
        while len(Ts) < frames and time.time() - t0 < timeout:
            T_cam_m = self.loc.detect(self.r.frame(), Kmat, dist)
            if T_cam_m is not None:
                Ts.append(self.r.camera_pose() @ T_cam_m)
            self.r.sleep(0.05)
        if len(Ts) < max(2, frames // 2):
            raise PressError("ArUco tag not visible from the observe pose")
        self.last_marker = average_poses(Ts)
        return self.last_marker

    def state(self, frames=5):
        votes = {}
        for _ in range(frames):
            label, conf, _ = self.clf.predict(self.r.frame())
            votes[label] = votes.get(label, 0) + conf
            self.r.sleep(0.1)
        return max(votes, key=votes.get) if votes else "unknown"

    # ---------------------------------------------------------------- teaching
    def teach_from_tool(self, T_world_marker=None):
        """Call with the finger resting on the lever tip (lever in its UP / off position)."""
        T = T_world_marker if T_world_marker is not None else self.last_marker
        if T is None:
            raise PressError("locate the tag first")
        p = np.append(self.r.tool(), 1.0)
        off = (np.linalg.inv(T) @ p)[:3]
        self.pc["lever_in_marker"] = off.round(5).tolist()
        self.log(f"taught lever offset in tag frame: {np.round(off*1000,1)} mm")
        return off

    def lever_point(self, T_world_marker):
        off = self.pc.get("lever_in_marker")
        if off is None:
            raise PressError("press point not taught yet (run scripts/teach_press.py)")
        return (T_world_marker @ np.append(off, 1.0))[:3]

    # ---------------------------------------------------------------- acting
    def press_once(self, extra_depth=0.0):
        self.observe()
        T = self.locate_marker()
        P = self.lever_point(T)
        A = P + [0, 0, self.pc["approach_height_m"]]
        D = P - [0, 0, self.pc["press_depth_m"] + extra_depth]
        self.log(f"lever at {np.round(P*1000,1)} mm; pressing to {np.round(D*1000,1)}")
        self.r.move_joints(K.ik(A), settle=0.3)
        self.r.move_line(A, D, speed_m_s=0.02)
        self.r.sleep(0.4)
        self.r.move_line(D, A, speed_m_s=0.04)
        self.observe()

    def press_until_on(self):
        attempts = self.pc["max_attempts"]
        for k in range(attempts):
            try:
                self.press_once(extra_depth=k * self.pc["extra_depth_per_retry_m"])
            except (PressError, ValueError) as e:
                self.log(f"press attempt {k+1} failed: {e}")
                continue
            s = self.state()
            self.log(f"after attempt {k+1}: cooker looks {s.upper()}")
            if s == "on":
                return {"ok": True, "attempts": k + 1}
        return {"ok": False, "attempts": attempts}
