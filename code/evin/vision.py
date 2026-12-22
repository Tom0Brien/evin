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
            # a blob that touches the picture's edge is cut off, so its outline is wrong: another look sees all of it
            x, y, w, h = stats[i, :4]
            if x <= 1 or y <= 1 or x + w >= img.shape[1] - 1 or y + h >= img.shape[0] - 1:
                continue
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                outline = cv2.convexHull(max(cs, key=cv2.contourArea)).reshape(-1, 2)
                found.append({"colour": name, "u": float(cent[i][0]), "v": float(cent[i][1]),
                              "area": int(stats[i, cv2.CC_STAT_AREA]), "outline": outline.astype(float).tolist()})
    return sorted(found, key=lambda o: -o["area"])

def block_from_outline(pts, cam, h):
    """Where a box-shaped block of height h lies, from its outline seen by the camera.

    pts: the outline's points projected onto the desk (z = 0), metres; cam: the camera's position.
    The outline is the block's foot plus its top, thrown outward from the camera by s = cam_z / (cam_z - h). So its
    edges run along the block's sides, except the short ones that join foot and top.
    -> (centre xy, direction of side a in deg, length a, length b), or None."""
    pts = np.asarray(pts, np.float32)[:, :2]
    if len(pts) < 4 or cam[2] <= h:
        return None
    poly = cv2.approxPolyDP((pts * 1000).reshape(-1, 1, 2), 2.0, True).reshape(-1, 2)
    e = np.roll(poly, -1, 0) - poly
    length, ang = np.hypot(e[:, 0], e[:, 1]), np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 90
    off = lambda x: (ang - x + 45) % 90 - 45
    votes = [(length ** 2 * (np.abs(off(x)) < 6)).sum() for x in ang]       # long edges that agree (mod 90 deg)
    x = ang[int(np.argmax(votes))]; w = length ** 2 * (np.abs(off(x)) < 6)
    yaw = x + (off(x) * w).sum() / w.sum()
    s = cam[2] / (cam[2] - h)
    centre, size = np.zeros(2), []
    for a in np.radians([yaw, yaw + 90]):
        n = np.array([np.cos(a), np.sin(a)]); t = pts @ n; lo, hi, c = t.min(), t.max(), cam[:2] @ n
        if (lo + hi) / 2 < c:                                             # measure away from the camera
            n, lo, hi, c = -n, -hi, -lo, -c
        # near side: the foot's edge, or the top's if the camera is right above; far side: the top's edge
        far = c + (hi - c) / s
        near = lo if lo >= c else c + (lo - c) / s
        size.append(far - near); centre += n * (far + near) / 2
    return centre, float(yaw), float(size[0]), float(size[1])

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
