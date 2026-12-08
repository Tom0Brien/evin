"""Watches the cooker and decides when an OFF is a *false* OFF worth fixing.

Rules (deliberately conservative - a cooker that clicks off can be its thermal protection
telling you the pot is dry, and forcing it back on repeatedly is a fire risk):
  * Only while ARMED by a human, and only after the camera has seen it ON since arming.
  * An ON -> OFF change that lasts `debounce_s`, inside `false_off_window_min` of arming,
    counts as a false off. After the window an OFF is treated as "rice done".
  * At most `max_recoveries_per_cook` presses, at least `min_gap_between_recoveries_s` apart.
    After that it raises an ALERT and stops touching anything.
"""
import collections, json, threading, time, urllib.request

class Monitor:
    def __init__(self, robot, press, classifier, cfg, log=None):
        self.r, self.press, self.clf = robot, press, classifier
        self.mc = cfg["monitor"]
        self.notify_url = cfg["monitor"].get("notify_url")   # e.g. https://ntfy.sh/<your-secret-topic>
        self.events = collections.deque(maxlen=200)
        self.ext_log = log
        self.mode = "idle"            # idle | watching | recovering | done | alert
        self.armed_at = None
        self.seen_on = False
        self.recoveries = 0
        self.last_recovery = 0.0
        self.raw = ("unknown", 0.0)
        self.stable, self._pending, self._since = "unknown", None, 0.0
        self._retry_at = None
        self._stop = threading.Event()
        self._busy = threading.Lock()

    # ---------------------------------------------------------------- public API (web app)
    def log(self, msg, level="info"):
        e = {"t": time.time(), "level": level, "msg": msg}
        self.events.append(e)
        if self.ext_log:
            self.ext_log(msg)
        if level in ("alert", "action") and self.notify_url:
            threading.Thread(target=self._push, args=(msg,), daemon=True).start()

    def _push(self, msg):
        try:
            urllib.request.urlopen(urllib.request.Request(self.notify_url, data=msg.encode(), method="POST"), timeout=5)
        except Exception:
            pass

    def arm(self):
        self.mode, self.armed_at, self.recoveries = "watching", time.time(), 0
        self.seen_on = self.stable == "on"          # already cooking when armed (the usual case)
        self.log("armed: watching for a false OFF" + ("" if self.seen_on else " (waiting to see it ON first)"))

    def disarm(self):
        self.mode, self.armed_at = "idle", None
        self.log("disarmed")

    def status(self):
        return {"mode": self.mode, "state": self.stable, "raw": self.raw[0], "confidence": round(self.raw[1], 3),
                "armed_minutes": round((time.time() - self.armed_at) / 60, 1) if self.armed_at else None,
                "seen_on": self.seen_on, "recoveries": self.recoveries,
                "joints_deg": [round(float(x), 1) for x in (self.r.joints() * 57.2958)],
                "busy": self._busy.locked()}

    def manual_press(self):
        if not self._busy.acquire(blocking=False):
            return False
        threading.Thread(target=self._recover, args=("manual",), daemon=True).start()
        return True

    # ---------------------------------------------------------------- loop
    def tick(self):
        label, conf, _ = self.clf.predict(self.r.frame())
        self.raw = (label, conf)
        now = time.time()
        if conf >= self.mc["min_confidence"] and label != "unknown":
            if label != self._pending:
                self._pending, self._since = label, now
            elif label != self.stable and now - self._since >= self.mc["debounce_s"]:
                prev, self.stable = self.stable, label
                self.log(f"cooker state: {prev.upper()} -> {label.upper()}")
                self._on_change(prev, label, now)
        if self._retry_at and now >= self._retry_at and self.stable == "off":
            self._on_change("on", "off", now)        # gap has passed and it is still off

    def _on_change(self, prev, new, now):
        self._retry_at = None
        if self.mode not in ("watching",):
            return
        if new == "on":
            self.seen_on = True
            return
        if new != "off" or not self.seen_on:
            return
        mins = (now - self.armed_at) / 60
        if mins > self.mc["false_off_window_min"]:
            self.mode = "done"
            self.log(f"switched OFF after {mins:.0f} min - treating as cooked", "action")
            return
        self.log(f"FALSE OFF detected {mins:.1f} min after arming", "alert")
        if not self.mc["auto_recover"]:
            return
        if self.recoveries >= self.mc["max_recoveries_per_cook"]:
            self.mode = "alert"
            self.log("recovery limit reached - not pressing again. Check the cooker!", "alert")
            return
        if now - self.last_recovery < self.mc["min_gap_between_recoveries_s"]:
            self._retry_at = self.last_recovery + self.mc["min_gap_between_recoveries_s"]
            self.log(f"too soon after the last recovery - will re-check in {self._retry_at - now:.0f} s", "warn")
            return
        if self._busy.acquire(blocking=False):
            threading.Thread(target=self._recover, args=("auto",), daemon=True).start()

    def _recover(self, why):
        try:
            self.mode, self.recoveries, self.last_recovery = "recovering", self.recoveries + 1, time.time()
            self.log(f"pressing the switch ({why}, attempt set {self.recoveries})", "action")
            res = self.press.press_until_on()
            if res["ok"]:
                self.log(f"cooker back ON after {res['attempts']} press(es)", "action")
                self.mode = "watching" if self.armed_at else "idle"
                self.stable, self._pending = "on", "on"
            else:
                self.mode = "alert"
                self.log("could not turn the cooker back on", "alert")
        except Exception as e:
            self.mode = "alert"
            self.log(f"recovery error: {e}", "alert")
        finally:
            self._busy.release()

    def run(self, period=0.5):
        while not self._stop.is_set():
            if not self._busy.locked():
                try:
                    self.tick()
                except Exception as e:
                    self.log(f"monitor error: {e}", "warn")
            time.sleep(period)

    def stop(self):
        self._stop.set()
