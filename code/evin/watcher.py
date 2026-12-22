"""Watchers: "look at something, and act when its state changes" - the general form of the
rice-cooker job. Each watcher in config["watchers"] has a classifier (ONNX), an observe pose,
a trigger (from -> to), an action (a skill + args) and a verification label.

Safety rules (kept from the rice-cooker design, on purpose):
  * acts only while ARMED by a person, and only after it has seen the "from" state since arming
  * a change counts only if it persists for debounce_s, and only within window_min of arming
  * at most max_actions per arming, at least min_gap_s apart; then ALERT and hands off
"""
import collections, threading, time, urllib.request

class Watcher:
    def __init__(self, name, wcfg, robot, skills, classifier, log):
        self.name, self.c, self.r, self.sk, self.clf, self._log = name, wcfg, robot, skills, classifier, log
        self.mode = "idle"          # idle | watching | acting | done | alert
        self.armed_at = None
        self.seen_from = False
        self.actions = 0
        self.last_action = 0.0
        self.raw = ("unknown", 0.0)
        self.stable, self._pending, self._since = "unknown", None, 0.0
        self._retry_at = None

    def log(self, msg, level="info"):
        self._log(f"[{self.name}] {msg}", level)

    def arm(self):
        self.mode, self.armed_at, self.actions = "watching", time.time(), 0
        self.seen_from = self.stable == self.c["trigger"]["from"]
        self.log("armed" + ("" if self.seen_from else f" (waiting to see it {self.c['trigger']['from'].upper()} first)"))

    def disarm(self):
        self.mode, self.armed_at = "idle", None
        self.log("disarmed")

    def status(self):
        return {"name": self.name, "mode": self.mode, "state": self.stable, "raw": self.raw[0],
                "confidence": round(self.raw[1], 3), "actions": self.actions,
                "armed_minutes": round((time.time() - self.armed_at) / 60, 1) if self.armed_at else None}

    def tick(self, frame):
        label, conf, _ = self.clf.predict(frame)
        self.raw = (label, conf)
        now = time.time()
        if conf >= self.c["min_confidence"] and label != "unknown":
            if label != self._pending:
                self._pending, self._since = label, now
            elif label != self.stable and now - self._since >= self.c["debounce_s"]:
                prev, self.stable = self.stable, label
                self.log(f"state {prev.upper()} -> {label.upper()}")
                self._on_change(prev, label, now)
        if self._retry_at and now >= self._retry_at and self.stable == self.c["trigger"]["to"]:
            self._on_change(self.c["trigger"]["from"], self.stable, now)

    def _on_change(self, prev, new, now):
        self._retry_at = None
        if self.mode != "watching":
            return
        t = self.c["trigger"]
        if new == t["from"]:
            self.seen_from = True
            return
        if new != t["to"] or not self.seen_from:
            return
        mins = (now - self.armed_at) / 60
        if mins > self.c["window_min"]:
            self.mode = "done"
            self.log(f"{t['to'].upper()} after {mins:.0f} min - treating as finished", "action")
            return
        self.log(f"unexpected {t['from'].upper()} -> {t['to'].upper()} at {mins:.1f} min", "alert")
        if self.actions >= self.c["max_actions"]:
            self.mode = "alert"
            self.log("action limit reached - not acting again. Please check!", "alert")
            return
        if now - self.last_action < self.c["min_gap_s"]:
            self._retry_at = self.last_action + self.c["min_gap_s"]
            self.log(f"too soon after the last action - re-checking in {self._retry_at - now:.0f} s", "warn")
            return
        self.act()

    def act(self):
        self.mode, self.actions, self.last_action = "acting", self.actions + 1, time.time()
        a = self.c["action"]
        self.log(f"running {a['skill']} {a.get('args', {})}", "action")
        try:
            self.sk.run(a["skill"], **a.get("args", {}))
            # verify from the observe pose
            self.r.arm_to(__import__("numpy").radians(self.c["observe_pose_deg"]), settle=0.6)
            votes = collections.Counter()
            for _ in range(5):
                lab, conf, _ = self.clf.predict(self.r.frame()); votes[lab] += conf; self.r.sleep(0.1)
            ok = votes.most_common(1)[0][0] == self.c["verify_label"] if votes else False
            if ok:
                self.mode, self.stable, self._pending = "watching", self.c["verify_label"], self.c["verify_label"]
                self.log(f"verified {self.c['verify_label'].upper()}", "action")
            else:
                self.mode = "alert"
                self.log("action did not work", "alert")
        except Exception as e:
            self.mode = "alert"
            self.log(f"action failed: {e}", "alert")


class Brain:
    """Owns the watchers, the event log and notifications; runs one loop that looks through
    the head camera whenever the arm is idle."""
    def __init__(self, robot, skills, cfg, classifiers):
        self.r, self.sk, self.cfg = robot, skills, cfg
        self.events = collections.deque(maxlen=300)
        self.notify_url = cfg["web"].get("notify_url")
        self.watchers = {n: Watcher(n, w, robot, skills, classifiers[n], self.log)
                         for n, w in cfg["watchers"].items() if n in classifiers}
        self.busy = threading.Lock()
        self.task = None
        self.overheated = False          # set by evin.heat.HeatGuard
        self._stop = threading.Event()

    def log(self, msg, level="info"):
        self.events.append({"t": time.time(), "level": level, "msg": msg})
        print(time.strftime("%H:%M:%S"), msg, flush=True)
        if level in ("alert", "action") and self.notify_url:
            threading.Thread(target=self._push, args=(msg,), daemon=True).start()

    def _push(self, msg):
        try:
            urllib.request.urlopen(urllib.request.Request(self.notify_url, data=msg.encode(), method="POST"), timeout=5)
        except Exception:
            pass

    def run_skill(self, name, args):
        """Start a skill in the background (the web app calls this). False if busy."""
        if getattr(self, "estopped", False):
            self.log(f"{name} refused: E-STOP is pressed", "warn")
            return False
        if self.overheated and name != "home":
            self.log(f"{name} refused: a servo is too hot. Press Home and wait.", "warn")
            return False
        if not self.busy.acquire(blocking=False):
            return False
        def go():
            self.task = name
            try:
                self.r.stop_flag.clear()
                res = self.sk.run(name, **args)
                quiet = name in ("goto", "grip")
                if not quiet or not res.get("ok"):
                    self.log(f"{name} finished: {res}", "action" if res.get("ok") else "warn")
            except Exception as e:
                self.log(f"{name} failed: {e}", "warn")
                if self.r.face:
                    self.r.face.set("sad", 3)
            finally:
                self.task = None
                self.busy.release()
        threading.Thread(target=go, daemon=True).start()
        return True

    def stop(self):
        self.r.stop_flag.set()
        self.log("STOP pressed - motion halted", "alert")

    def loop(self, period=0.5):
        while not self._stop.is_set():
            active = [w for w in self.watchers.values() if w.mode in ("watching",)]
            if active and self.busy.acquire(blocking=False):
                try:
                    for w in active:
                        self.r.arm_to(__import__("numpy").radians(w.c["observe_pose_deg"]), settle=0.3)
                        w.tick(self.r.frame())
                finally:
                    self.busy.release()
            time.sleep(period)
