"""Optional but recommended: measure the webcam's intrinsics so tag distances are accurate.

Print a chessboard with 9x6 inner corners (10x7 squares) on A4, tape it flat to card,
measure one square in mm, then:

    python scripts/calibrate_camera.py --square-mm 25

Hold the board at ~20 different angles/distances in front of the head camera; press space to
grab each view (it only keeps views where the board is found), enter to solve and save.
Runs headless: it prints progress and saves the preview to calib_preview.jpg.
"""
import argparse, os, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evin import config
from evin.camera import Camera
from _keys import getch

ap = argparse.ArgumentParser(); ap.add_argument("--square-mm", type=float, required=True)
ap.add_argument("--cols", type=int, default=9); ap.add_argument("--rows", type=int, default=6)
a = ap.parse_args()
cfg = config.load()
cfg["camera"]["focus"] = None
cam = Camera(cfg["camera"])
# Focusing changes the picture's scale a little, so an autofocus camera is locked at one distance and stays there
print("hold the board about 20 cm from the camera while it focuses..."); time.sleep(4)
focus = cam.cap.get(cv2.CAP_PROP_FOCUS)
if focus > 0:
    cam.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0); cam.cap.set(cv2.CAP_PROP_FOCUS, focus); cfg["camera"]["focus"] = focus
    print(f"focus locked at {focus:.0f}")
objp = np.zeros((a.rows * a.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_mm / 1000
obj, img = [], []
print("space = capture, enter = solve")
while True:
    k = getch()
    if k in "\r\n": break
    f = cam.read(); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(g, (a.cols, a.rows))
    if ok:
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj.append(objp); img.append(c)
        cv2.drawChessboardCorners(f, (a.cols, a.rows), c, ok); cv2.imwrite("calib_preview.jpg", f)
    print(f"views: {len(img)} ({'found' if ok else 'board not found'})")
if len(img) < 8:
    sys.exit("need at least 8 good views")
rms, Km, dist, _, _ = cv2.calibrateCamera(obj, img, g.shape[::-1], None, None)
print(f"RMS reprojection error {rms:.3f} px (good: < 0.5)")
cfg["camera"].update(fx=Km[0, 0], fy=Km[1, 1], cx=Km[0, 2], cy=Km[1, 2], dist=dist.ravel().tolist())
config.save(cfg); cam.close(); print("saved", config.PATH)
