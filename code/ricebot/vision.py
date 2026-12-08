"""Vision: ArUco tag pose (where is the switch?) and cooker state classifier (is it ON?)."""
import os
import cv2
import numpy as np
from .camera import rotate

# ------------------------------------------------------------------ ArUco tag
class MarkerLocator:
    def __init__(self, cfg):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dict"]))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)
        self.id = cfg["id"]
        s = cfg["size_m"] / 2
        # OpenCV marker frame: origin at centre, x right, y up, z out of the tag toward the camera
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)

    def detect(self, img, K, dist):
        """Returns 4x4 T_cam_marker or None."""
        if img is None:
            return None
        corners, ids, _ = self.det.detectMarkers(img)
        if ids is None:
            return None
        for c, i in zip(corners, ids.flatten()):
            if i == self.id:
                ok, rvec, tvec = cv2.solvePnP(self.obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    return None
                T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
                return T
        return None

def average_poses(Ts):
    """Average a list of 4x4 poses (positions mean, rotation via SVD projection)."""
    p = np.mean([T[:3, 3] for T in Ts], 0)
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], 0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T

# ------------------------------------------------------------------ state classifier
class StateClassifier:
    """ONNX image classifier (train with scripts/train_classifier.py). Runs with OpenCV's DNN
    module, so the Pi needs no PyTorch. Falls back to an indicator-light colour heuristic
    (config classifier.light_roi) until a model exists - handy for auto-labelling data."""
    MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, cfg, rotate_how="none", base_dir="."):
        self.cfg = cfg
        self.rot = rotate_how
        self.labels = cfg["labels"]
        path = cfg["onnx_path"]
        path = path if os.path.isabs(path) else os.path.join(base_dir, path)
        self.net = cv2.dnn.readNetFromONNX(path) if os.path.exists(path) else None
        self.size = cfg["input_size"]

    def preprocess(self, img_bgr):
        img = rotate(img_bgr, self.rot)
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
        x = (x - self.MEAN) / self.STD
        return x.transpose(2, 0, 1)[None].astype(np.float32)

    def predict(self, img_bgr):
        """-> (label, confidence, probs dict)"""
        if img_bgr is None:
            return "unknown", 0.0, {}
        if self.net is None:
            return self._heuristic(img_bgr)
        self.net.setInput(self.preprocess(img_bgr))
        z = self.net.forward().ravel()
        p = np.exp(z - z.max()); p /= p.sum()
        i = int(np.argmax(p))
        return self.labels[i], float(p[i]), dict(zip(self.labels, map(float, p)))

    def _heuristic(self, img_bgr):
        roi = self.cfg.get("light_roi")          # [x, y, w, h] in the rotated display image
        if not roi:
            return "unknown", 0.0, {}
        img = rotate(img_bgr, self.rot)
        x, y, w, h = roi
        hsv = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 120, 150), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 150), (180, 255, 255))
        frac = float(red.mean() / 255)
        on = frac > self.cfg.get("light_on_fraction", 0.08)
        conf = min(1.0, 0.5 + abs(frac - 0.08) * 5)
        return ("on" if on else "off"), conf, {"red_fraction": frac}
