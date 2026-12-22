"""Threaded USB webcam reader: always hands back the newest frame (no stale buffer lag)."""
import threading, time
import cv2
import numpy as np

ROT = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}

def rotate(img, how):
    return img if (img is None or how in (None, "none")) else cv2.rotate(img, ROT[how])

def intrinsics_from(cfg, w, h):
    if cfg.get("fx"):
        K = np.array([[cfg["fx"], 0, cfg["cx"]], [0, cfg["fy"], cfg["cy"]], [0, 0, 1]], float)
    else:   # rough guess from the horizontal field of view - calibrate for best results
        f = (w / 2) / np.tan(np.radians(cfg.get("hfov_deg", 60)) / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
    return K, np.array(cfg.get("dist", [0, 0, 0, 0, 0]), float)

class Camera:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg["device"], cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # USB2 cams need MJPG for 720p30
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        focus = cfg.get("focus")
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if focus is None else 0)      # cameras without autofocus ignore this
        if focus is not None:
            self.cap.set(cv2.CAP_PROP_FOCUS, float(focus))
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or cfg["width"]
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or cfg["height"]
        self._frame, self._t = None, 0.0
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._run:
            ok, f = self.cap.read()
            if ok:
                # turned the right way up here, so that everything after this sees an upright picture
                self._frame, self._t = (cv2.rotate(f, cv2.ROTATE_180) if self.cfg.get("upside_down") else f), time.time()
            else:
                time.sleep(0.1)

    def read(self, max_age=1.0):
        return self._frame if (time.time() - self._t) < max_age else None

    def intrinsics(self):
        return intrinsics_from(self.cfg, self.w, self.h)

    def close(self):
        self._run = False
        self.cap.release()
