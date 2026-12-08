"""Settings live in config.json next to the code (created with defaults on first run)."""
import copy, json, os

PATH = os.environ.get("RICEBOT_CONFIG", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json"))

DEFAULTS = {
    "servos": {
        # channel on the PCA9685, servo angle (deg, 0-180) at joint zero, direction (+1/-1),
        # joint limits (deg). Fill in with scripts/calibrate_servos.py.
        "base_yaw":       {"channel": 0, "zero_deg": 90, "sign": 1, "min": -90, "max": 90},
        "shoulder_pitch": {"channel": 1, "zero_deg": 20, "sign": 1, "min": -15, "max": 155},
        "elbow_pitch":    {"channel": 2, "zero_deg": 160, "sign": 1, "min": -150, "max": 25},
        "pulse_min_us": 500, "pulse_max_us": 2500,
        "max_speed_deg_s": 60,
    },
    "camera": {
        "device": 0, "width": 640, "height": 480,
        # intrinsics: replace with scripts/calibrate_camera.py output for accurate tag poses
        "fx": None, "fy": None, "cx": None, "cy": None, "hfov_deg": 60, "dist": [0, 0, 0, 0, 0],
        "rotate_display": "ccw",     # how to rotate frames for humans/classifier: none|cw|ccw|180
    },
    "aruco": {"dict": "DICT_4X4_50", "id": 0, "size_m": 0.030},
    "press": {
        "observe_pose_deg": [0, 120, -130],
        "lever_in_marker": None,       # taught with scripts/teach_press.py
        "approach_height_m": 0.030,
        "press_depth_m": 0.018,
        "extra_depth_per_retry_m": 0.004,
        "max_attempts": 2,
    },
    "monitor": {
        "debounce_s": 4.0,
        "min_confidence": 0.85,
        "auto_recover": True,
        "max_recoveries_per_cook": 2,   # SAFETY: never fight the cooker's own protection
        "min_gap_between_recoveries_s": 120,
        "false_off_window_min": 25,     # only an OFF within this many minutes of arming counts as false
    },
    "classifier": {"onnx_path": "models/cooker_state.onnx", "input_size": 224, "labels": ["off", "on", "unknown"]},
    "web": {"host": "0.0.0.0", "port": 8443, "username": "admin", "password_hash": None,
            "session_secret": None, "certfile": "certs/cert.pem", "keyfile": "certs/key.pem"},
}

def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a

def load(path=PATH):
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(path):
        with open(path) as f:
            _merge(cfg, json.load(f))
    return cfg

def save(cfg, path=PATH):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)     # holds the password hash and session secret
    except OSError:
        pass
