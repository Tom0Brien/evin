"""Pause Evin when a servo gets too hot.

A joint that holds a load for a long time warms its servo, and the printed parts around it soften before the servo's
own protection steps in. Above config["servos"]["max_temp_c"] this stops the running skill, disarms the watchers and
refuses new skills except Home (the pose that needs the least torque) until every servo is 8 degrees cooler. It never
lets the arm go limp by itself, because that would drop it.
"""
import threading, time

ALLOWED = ("home",)


class HeatGuard:
    def __init__(self, robot, brain, cfg, period_s=5.0, start=True):
        self.r, self.brain, self.period = robot, brain, period_s
        self.limit = (cfg.get("servos") or {}).get("max_temp_c")
        if start and self.limit:
            threading.Thread(target=self._loop, daemon=True).start()

    def check(self):
        temps = {j: t["temp"] for j, t in self.r.telemetry().items() if "temp" in t}
        if not temps:
            return
        joint = max(temps, key=temps.get); hot = temps[joint]
        if hot > self.limit and not self.brain.overheated:
            self.brain.overheated = True
            self.r.stop_flag.set()
            for w in self.brain.watchers.values():
                w.disarm()
            self.brain.log(f"{joint} servo is at {hot} °C (limit {self.limit}): stopped, watchers disarmed. "
                           "Press Home and let it cool down.", "alert")
        elif self.brain.overheated and hot < self.limit - 8:
            self.brain.overheated = False
            self.brain.log(f"servos have cooled down (hottest {hot} °C). Arm the watchers again if you need them.", "alert")

    def _loop(self):
        while True:
            try:
                self.check()
            except Exception as e:
                self.brain.log(f"could not read the servo temperatures: {e}", "warn")
                time.sleep(60)
            time.sleep(self.period)
