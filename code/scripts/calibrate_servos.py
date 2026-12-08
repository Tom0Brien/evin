"""Step 1 after assembly: find each servo's angle at joint zero and its direction.

    python scripts/calibrate_servos.py

Keys: a/d = -/+1 deg, A/D = -/+5 deg, enter = accept, q = quit without saving.
Zero poses:  base  - arm pointing straight at the cooker (forward)
             shoulder - upper arm horizontal
             elbow - forearm in a straight line with the upper arm
Do it with the horns screwed on but BEFORE tightening everything, so you can re-seat a horn
by one spline tooth if a joint can't reach its range.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ricebot import config
from ricebot.pca9685 import PCA9685
from ricebot.robot import JOINTS

# joint range (deg) the press + observe motions need
NEEDED = {"base_yaw": (-60, 60), "shoulder_pitch": (-10, 140), "elbow_pitch": (-140, 15)}

def getch():
    import termios, tty
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd); return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)

def main():
    cfg = config.load(); s = cfg["servos"]; pca = PCA9685()
    us = lambda deg: s["pulse_min_us"] + (s["pulse_max_us"] - s["pulse_min_us"]) * deg / 180
    try:
        for j in JOINTS:
            c = s[j]; deg = float(c["zero_deg"])
            print(f"\n== {j} (channel {c['channel']}) - jog to the ZERO pose")
            while True:
                pca.set_pulse_us(c["channel"], us(deg))
                print(f"\r  servo angle {deg:6.1f}  ", end="", flush=True)
                k = getch()
                if k in "\r\n": break
                if k == "q": print("\naborted"); return
                deg += {"a": -1, "d": 1, "A": -5, "D": 5}.get(k, 0)
                deg = max(0, min(180, deg))
            c["zero_deg"] = deg
            print(f"\n  now nudging +15 deg: did the joint move UP (shoulder/elbow) or LEFT/CCW from above (base)? [y/n]")
            pca.set_pulse_us(c["channel"], us(min(180, deg + 15)))
            c["sign"] = 1 if getch().lower() == "y" else -1
            pca.set_pulse_us(c["channel"], us(deg))
            lo, hi = sorted([(0 - deg) * c["sign"], (180 - deg) * c["sign"]])
            print(f"  sign {c['sign']:+d}; reachable joint range {lo:.0f}..{hi:.0f} deg "
                  f"(limits set to {max(lo, c['min']):.0f}..{min(hi, c['max']):.0f})")
            need = NEEDED[j]
            if lo > need[0] or hi < need[1]:
                print(f"  WARNING: {j} needs {need[0]}..{need[1]} deg but this horn position only allows "
                      f"{lo:.0f}..{hi:.0f}. Re-seat the horn a few spline teeth toward the short end and redo.")
            c["min"], c["max"] = max(lo, c["min"]), min(hi, c["max"])
        config.save(cfg); print("\nsaved", config.PATH)
    finally:
        pca.close()

if __name__ == "__main__":
    main()
