"""Test the taught press once (watch it, hand near the power plug)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ricebot import config
from ricebot.robot import RealRobot
from ricebot.vision import MarkerLocator, StateClassifier
from ricebot.press import PressController

cfg = config.load()
r = RealRobot(cfg)
try:
    pc = PressController(r, cfg, MarkerLocator(cfg["aruco"]),
                         StateClassifier(cfg["classifier"], cfg["camera"]["rotate_display"], os.path.dirname(config.PATH)))
    print(pc.press_until_on())
finally:
    r.close()
