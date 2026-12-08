"""Assembly helper: drive all three servos to the middle of their travel (90 deg) and hold.

    python scripts/center_servos.py        # Ctrl+C to release

Fit the horns/links while this runs so every joint starts mid-range:
  base      - arm facing straight forward
  shoulder  - upper arm tilted up ~70 deg (a little short of vertical)
  elbow     - forearm roughly level, pointing forward
calibrate_servos.py then measures the exact zero and direction.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ricebot import config
from ricebot.pca9685 import PCA9685
from ricebot.robot import JOINTS

cfg = config.load(); s = cfg["servos"]; pca = PCA9685()
mid = (s["pulse_min_us"] + s["pulse_max_us"]) / 2
for j in JOINTS:
    pca.set_pulse_us(s[j]["channel"], mid)
print("servos held at 90 deg - fit the horns now. Ctrl+C to release.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pca.close()
