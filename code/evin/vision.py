"""Vision helpers: ArUco tags (where is the tray / the switch?), coloured-object finder
(what can I pick up?) and a generic ONNX state classifier (is the cooker ON?)."""
import os
import cv2
import numpy as np

# ------------------------------------------------------------------ tags
class Tags:
    def __init__(self, dict_name="DICT_4X4_50", size_m=0.030):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)
        s = size_m / 2
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)

    def detect(self, img, K, dist):
        """-> {id: 4x4 T_cam_tag}"""
        out = {}
        if img is None:
            return out
        corners, ids, _ = self.det.detectMarkers(img)
        if ids is None:
            return out
        for c, i in zip(corners, ids.flatten()):
            ok, rvec, tvec = cv2.solvePnP(self.obj, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
                out[int(i)] = T
        return out

def average_poses(Ts):
    p = np.mean([T[:3, 3] for T in Ts], 0)
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], 0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T

# ------------------------------------------------------------------ coloured objects
# HSV ranges (OpenCV H is 0-179). Tune with the dashboard's colour picker if your lighting differs.
COLOURS = {
    "red":    [((0, 110, 80), (8, 255, 255)), ((170, 110, 80), (179, 255, 255))],
    "yellow": [((18, 110, 110), (35, 255, 255))],
    "teal":   [((78, 90, 70), (100, 255, 255))],
    "green":  [((40, 80, 60), (77, 255, 255))],
}

def find_objects(img, colours=None, min_area=250):
    """-> list of {colour, u, v, area} for blobs of the given colours, biggest first."""
    if img is None:
        return []
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    found = []
    for name in (colours or COLOURS):
        mask = None
        for lo, hi in COLOURS[name]:
            m = cv2.inRange(hsv, lo, hi)
            mask = m if mask is None else mask | m
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            # Evin's own coral bill pokes into the bottom of the picture: ignore blobs touching that edge
            if stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] >= img.shape[0] - 2:
                continue
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                box = cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero((lab == i).astype(np.uint8))))
                found.append({"colour": name, "u": float(cent[i][0]), "v": float(cent[i][1]),
                              "area": int(stats[i, cv2.CC_STAT_AREA]), "box": box.tolist()})
    return sorted(found, key=lambda o: -o["area"])

# ------------------------------------------------------------------ state classifier
class StateClassifier:
    """ONNX image classifier (scripts/train_classifier.py), run with OpenCV DNN - no PyTorch on the Pi."""
    MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, onnx_path, labels, input_size=224):
        self.labels, self.size = labels, input_size
        self.net = cv2.dnn.readNetFromONNX(onnx_path) if os.path.exists(onnx_path) else None

    @property
    def ready(self):
        return self.net is not None

    def predict(self, img):
        if img is None or self.net is None:
            return "unknown", 0.0, {}
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
        x = ((x - self.MEAN) / self.STD).transpose(2, 0, 1)[None].astype(np.float32)
        self.net.setInput(x)
        z = self.net.forward().ravel()
        p = np.exp(z - z.max()); p /= p.sum()
        i = int(np.argmax(p))
        return self.labels[i], float(p[i]), dict(zip(self.labels, map(float, p)))
