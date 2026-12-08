"""Evin's mood: a little state machine shown as animated eyes on the web dashboard.

(Evin has no screen on the robot itself - its one physical eye is the camera. The skills set a
mood as they work, and the dashboard draws it.)

Moods: idle (blinks, glances around), happy (^ ^), focus (narrowed, used while grasping),
look (eyes follow a target), surprised, sleepy, sad (something failed), love (heart eyes).
"""
import math, random, threading, time

MOODS = ("idle", "happy", "focus", "surprised", "sleepy", "sad", "love")

class Face:
    def __init__(self):
        self.mood = "idle"
        self.look = [0.0, 0.0]            # -1..1 horizontal, vertical
        self.blink = 0.0                  # 0 open .. 1 closed
        self._until = 0.0
        self._next_blink = time.time() + 2
        self._next_glance = time.time() + 3
        self._run = False

    def set(self, mood, seconds=None, look=None):
        if mood in MOODS:
            self.mood = mood
            self._until = time.time() + seconds if seconds else 0.0
        if look is not None:
            self.look = [max(-1, min(1, look[0])), max(-1, min(1, look[1]))]

    def state(self):
        return {"mood": self.mood, "look": [round(v, 2) for v in self.look], "blink": round(self.blink, 2)}

    def _tick(self):
        now = time.time()
        if self._until and now > self._until:
            self.mood, self._until = "idle", 0.0
        # blinking: quick close/open every 2-6 s
        if now > self._next_blink:
            phase = (now - self._next_blink) / 0.18
            self.blink = math.sin(min(phase, 1) * math.pi)
            if phase >= 1:
                self.blink = 0.0
                self._next_blink = now + random.uniform(2, 6)
        if self.mood == "idle" and now > self._next_glance:
            self.look = [random.uniform(-0.7, 0.7), random.uniform(-0.4, 0.4)]
            self._next_glance = now + random.uniform(1.5, 4)

    def start(self, fps=15):
        self._run = True
        def loop():
            while self._run:
                self._tick()
                time.sleep(1 / fps)
        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        self._run = False
