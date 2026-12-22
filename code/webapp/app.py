"""Evin's web app: dashboard (live camera, cute face, skills, jog, watchers, event log) and a
3D twin page that runs MuJoCo in the browser (WebAssembly) to try things before the real arm does.

Security model (it moves a robot arm next to a hot rice cooker, so it's locked down):
  * HTTPS only (self-signed cert from scripts/make_cert.sh, or put it behind Tailscale).
  * One user; password stored as a salted scrypt hash (scripts/set_password.py), never plaintext.
  * Signed, expiring session cookie: HttpOnly, Secure, SameSite=Strict.
  * CSRF token (from /api/status) required in a header on every state-changing POST.
  * Login throttling: 5 failures per IP -> 10 min lockout. Constant-time comparisons.
  * Strict security headers: CSP with no inline script, no framing, no referrer. The /twin page
    alone also allows 'wasm-unsafe-eval' + 'unsafe-eval' (MuJoCo's WebAssembly glue needs them);
    it still only loads scripts from this server.
  * Every route except /login and the static login assets requires a session (video, twin files too).
  * Skill names and arguments are checked against an allow-list; joint targets are clamped to limits.
Don't port-forward it to the internet; use Tailscale (free) to reach it from your phone.
"""
import base64, hashlib, hmac, json, os, secrets, time
import cv2
import numpy as np
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, RedirectResponse,
                               Response, StreamingResponse)
from fastapi.staticfiles import StaticFiles

from evin import kinematics as K
from evin.camera import rotate
from evin.face import MOODS
from evin.robot import JOINTS
from evin.skills import SKILLS, MANUAL

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "sim"))
SESSION_TTL = 12 * 3600
COOKIE = "evin_session"
CSP = ("default-src 'self'; img-src 'self' blob: data:; script-src 'self'{extra}; style-src 'self'; "
       "connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'")

# ------------------------------------------------------------------ password hashing (stdlib scrypt)
def hash_password(pw, salt=None):
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(h).decode()

def verify_password(pw, stored):
    try:
        _, s, h = stored.split("$")
        cand = hash_password(pw, base64.b64decode(s)).split("$")[2]
        return hmac.compare_digest(cand, h)
    except Exception:
        return False

# ------------------------------------------------------------------ signed session tokens
class Sessions:
    def __init__(self, secret: bytes):
        self.secret = secret
    def _sig(self, data: bytes):
        return base64.urlsafe_b64encode(hmac.new(self.secret, data, hashlib.sha256).digest()).decode()
    def make(self, user):
        payload = base64.urlsafe_b64encode(json.dumps(
            {"u": user, "exp": int(time.time()) + SESSION_TTL, "csrf": secrets.token_urlsafe(24)}).encode()).decode()
        return payload + "." + self._sig(payload.encode())
    def read(self, token):
        try:
            payload, sig = token.split(".")
            if not hmac.compare_digest(sig, self._sig(payload.encode())):
                return None
            d = json.loads(base64.urlsafe_b64decode(payload))
            return d if d["exp"] > time.time() else None
        except Exception:
            return None

def twin_files():
    """The files the in-browser twin needs: the MuJoCo scene, its meshes and textures."""
    out = ["scene.xml"]
    for sub in ("robot", "robot/meshes"):
        d = os.path.join(SIM_DIR, sub)
        if os.path.isdir(d):
            out += [f"{sub}/{f}" for f in sorted(os.listdir(d)) if f.lower().endswith((".stl", ".png", ".obj"))]
    return out

def _check_args(name, args):
    if not isinstance(args, dict):
        raise HTTPException(400, "args must be an object")
    hints = SKILLS[name]
    for k, v in args.items():
        if k not in hints:
            raise HTTPException(400, f"unknown argument {k!r} for {name}")
        h = hints[k]
        if isinstance(h, list) and v not in h:
            raise HTTPException(400, f"{k} must be one of {h}")
        if h == "number" and not (isinstance(v, (int, float)) and np.isfinite(v)):
            raise HTTPException(400, f"{k} must be a number")
        if h == "list" and not (isinstance(v, list) and len(v) == len(JOINTS)
                                and all(isinstance(x, (int, float)) and np.isfinite(x) for x in v)):
            raise HTTPException(400, f"{k} must be a list of {len(JOINTS)} numbers")
    return args


def create_app(robot, brain, cfg, mode="real", sim=None):
    """robot: evin.robot.Robot; brain: evin.watcher.Brain; sim: SimRobot when mode == "sim"."""
    web = cfg["web"]
    if not web.get("password_hash"):
        raise SystemExit("No password set. Run: python scripts/set_password.py")
    secret = (web.get("session_secret") or "").encode() or secrets.token_bytes(32)
    S = Sessions(secret)
    fails = {}          # ip -> [count, first_fail_time]
    rotate_how = cfg["camera"].get("rotate_display", "none")
    files = set(twin_files())

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        p = request.url.path
        public = p in ("/login", "/static/style.css", "/static/favicon.svg", "/static/face.js", "/static/login.js")
        if not public and (p.startswith("/static/") or p.startswith("/twin")):
            if not S.read(request.cookies.get(COOKIE, "")):            # static files need a session too
                return RedirectResponse("/login", 303) if p == "/twin" else Response(status_code=401)
        resp = await call_next(request)
        extra = " 'wasm-unsafe-eval' 'unsafe-eval'" if p == "/twin" else ""
        resp.headers.update({
            "Content-Security-Policy": CSP.format(extra=extra),
            "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Strict-Transport-Security": "max-age=31536000",
            "Cache-Control": "private, max-age=3600" if p.startswith(("/static/vendor/", "/twin/f/")) else "no-store",
            "Cross-Origin-Opener-Policy": "same-origin",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()"})
        return resp

    app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")

    def session(request: Request):
        s = S.read(request.cookies.get(COOKIE, ""))
        if not s:
            raise HTTPException(401, "login required")
        return s

    def post_ok(request: Request):
        s = session(request)
        tok = request.headers.get("x-csrf-token", "")
        if not hmac.compare_digest(tok, s["csrf"]):
            raise HTTPException(403, "bad csrf token")
        return s

    def page(name):
        return open(os.path.join(HERE, "static", name)).read()

    # ---------------------------------------------------------------- auth
    @app.get("/login", response_class=HTMLResponse)
    def login_form():
        return page("login.html")

    @app.post("/login")
    def login(request: Request, username: str = Form(..., max_length=64), password: str = Form(..., max_length=256)):
        ip = request.client.host if request.client else "?"
        n, t0 = fails.get(ip, [0, time.time()])
        if time.time() - t0 >= 600:
            n, t0 = 0, time.time()
        if n >= 5:
            return HTMLResponse(page("login.html").replace("<!--msg-->", "Too many attempts. Try again in 10 minutes."), 429)
        user_ok = hmac.compare_digest(username.encode(), web["username"].encode())
        pw_ok = verify_password(password, web["password_hash"])   # always run: no timing hint
        if not (user_ok and pw_ok):
            fails[ip] = [n + 1, t0]
            brain.log(f"failed login from {ip}", "warn")
            return HTMLResponse(page("login.html").replace("<!--msg-->", "Wrong username or password."), 401)
        fails.pop(ip, None)
        brain.log(f"login from {ip}")
        r = RedirectResponse("/", 303)
        r.set_cookie(COOKIE, S.make(username), max_age=SESSION_TTL, httponly=True, secure=True, samesite="strict")
        return r

    @app.post("/logout")
    def logout(request: Request):
        post_ok(request)
        r = JSONResponse({"ok": True}); r.delete_cookie(COOKIE)
        return r

    # ---------------------------------------------------------------- pages
    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        if not S.read(request.cookies.get(COOKIE, "")):
            return RedirectResponse("/login", 303)
        return page("index.html")

    @app.get("/twin", response_class=HTMLResponse)
    def twin(request: Request):
        return page("twin.html")

    @app.get("/twin/files.json")
    def twin_list(request: Request):
        session(request)
        return {"files": sorted(files)}

    @app.get("/twin/f/{path:path}")
    def twin_file(path: str, request: Request):
        session(request)
        if path not in files:                       # allow-list: no path tricks possible
            raise HTTPException(404)
        return FileResponse(os.path.join(SIM_DIR, path))

    # ---------------------------------------------------------------- api
    @app.get("/api/status")
    def status(request: Request):
        s = session(request)
        q = robot.joints()
        out = {
            "mode": mode, "csrf": s["csrf"], "time": time.time(),
            "joints": list(JOINTS),
            "q_deg": np.degrees(q).round(1).tolist(),
            "cmd_deg": np.degrees(robot.commanded()).round(1).tolist(),
            "tcp": K.tcp(q).round(4).tolist(),
            "face": robot.face.state() if robot.face else None,
            "task": brain.task, "holding": getattr(brain.sk, "holding", None),
            "watchers": [w.status() for w in brain.watchers.values()],
            "events": list(brain.events)[-40:],
        }
        if sim is not None:
            out["cooker_on"] = bool(sim.on)
        return out

    @app.get("/api/info")
    def info(request: Request):
        session(request)
        return {"mode": mode, "joints": list(JOINTS), "moods": list(MOODS),
                "skills": {k: v for k, v in SKILLS.items() if k not in MANUAL},
                "limits_deg": [np.degrees(robot.lo[i]).round(1).item() for i in range(len(JOINTS))],
                "limits_hi_deg": [np.degrees(robot.hi[i]).round(1).item() for i in range(len(JOINTS))],
                "geometry": K.G, "skill_cfg": cfg["skills"], "switches": cfg["switches"], "targets": cfg["targets"],
                "camera": {"width": cfg["camera"]["width"], "height": cfg["camera"]["height"]}}

    @app.post("/api/skill/{name}")
    async def skill(name: str, request: Request):
        post_ok(request)
        if name not in SKILLS:
            raise HTTPException(404, "unknown skill")
        try:
            args = await request.json() if int(request.headers.get("content-length") or 0) else {}
        except ValueError:
            raise HTTPException(400, "bad json")
        args = _check_args(name, args or {})
        if not brain.run_skill(name, args):
            raise HTTPException(409, f"busy with {brain.task}")
        return {"ok": True}

    @app.post("/api/stop")
    def stop(request: Request):
        post_ok(request)
        brain.stop()
        return {"ok": True}

    @app.post("/api/watch/{name}/{action}")
    def watch(name: str, action: str, request: Request):
        post_ok(request)
        w = brain.watchers.get(name)
        if w is None or action not in ("arm", "disarm"):
            raise HTTPException(404)
        w.arm() if action == "arm" else w.disarm()
        return {"ok": True}

    @app.post("/api/face/{mood}")
    def face(mood: str, request: Request):
        post_ok(request)
        if mood not in MOODS or not robot.face:
            raise HTTPException(404)
        robot.face.set(mood, 4)
        return {"ok": True}

    @app.post("/api/sim/trip")
    def trip(request: Request):
        post_ok(request)
        if sim is None:
            raise HTTPException(404, "only in --sim mode")
        sim.trip()
        brain.log("[sim] cooker tripped to WARM (a false OFF)", "warn")
        return {"ok": True}

    # ---------------------------------------------------------------- video
    def jpeg():
        f = robot.frame()
        if f is None:
            return None
        f = rotate(f, rotate_how)
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    @app.get("/snapshot.jpg")
    def snapshot(request: Request):
        session(request)
        b = jpeg()
        return Response(b, media_type="image/jpeg") if b else Response(status_code=503)

    @app.get("/stream")
    def stream(request: Request):
        session(request)
        def gen():
            t_end = time.time() + SESSION_TTL
            while time.time() < t_end:
                b = jpeg()
                if b:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n"
                time.sleep(0.2)          # 5 fps is plenty and keeps the Pi cool
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app
