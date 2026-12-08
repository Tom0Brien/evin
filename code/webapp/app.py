"""RiceBot dashboard: live camera, cooker state, arm/disarm, manual press, event log.

Security model (it can move a robot next to a heating appliance, so it's locked down):
  * HTTPS only (self-signed cert from scripts/make_cert.sh, or put it behind Tailscale).
  * One user; password stored as a salted scrypt hash (scripts/set_password.py), never plaintext.
  * Signed, expiring session cookie: HttpOnly, Secure, SameSite=Strict.
  * CSRF token required on every state-changing POST.
  * Login throttling: 5 failures per IP -> 10 min lockout. Constant-time comparisons.
  * Strict security headers (CSP without inline script, no framing, no referrer).
  * Every endpoint except /login requires a session - including the video stream.
Don't port-forward it to the internet; use Tailscale (free) to reach it from your phone.
"""
import base64, hashlib, hmac, json, os, secrets, time
import cv2
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_TTL = 12 * 3600
COOKIE = "ricebot_session"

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

def create_app(robot, monitor, cfg, rotate_how="none"):
    from ricebot.camera import rotate
    web = cfg["web"]
    if not web.get("password_hash"):
        raise SystemExit("No password set. Run: python scripts/set_password.py")
    secret = (web.get("session_secret") or "").encode() or secrets.token_bytes(32)
    S = Sessions(secret)
    fails = {}          # ip -> [count, first_fail_time]

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.update({
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; script-src 'self'; "
                                       "style-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
            "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
            "Strict-Transport-Security": "max-age=31536000", "Cache-Control": "no-store",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()"})
        return resp

    def session(request: Request):
        s = S.read(request.cookies.get(COOKIE, ""))
        if not s:
            raise HTTPException(401, "login required")
        return s

    def check_csrf(request: Request, s):
        tok = request.headers.get("x-csrf-token", "")
        if not hmac.compare_digest(tok, s["csrf"]):
            raise HTTPException(403, "bad csrf token")

    def page(name):
        return open(os.path.join(HERE, "static", name)).read()

    # ---------------------------------------------------------------- auth
    @app.get("/login", response_class=HTMLResponse)
    def login_form():
        return page("login.html")

    @app.post("/login")
    def login(request: Request, username: str = Form(...), password: str = Form(...)):
        ip = request.client.host if request.client else "?"
        n, t0 = fails.get(ip, [0, time.time()])
        if time.time() - t0 >= 600:
            n, t0 = 0, time.time()
        if n >= 5 and time.time() - t0 < 600:
            return HTMLResponse(page("login.html").replace("<!--msg-->", "Too many attempts. Try again in 10 minutes."), 429)
        user_ok = hmac.compare_digest(username, web["username"])
        pw_ok = verify_password(password, web["password_hash"])   # always run: no timing hint
        if not (user_ok and pw_ok):
            fails[ip] = [n + 1, t0]
            monitor.log(f"failed login from {ip}", "warn")
            return HTMLResponse(page("login.html").replace("<!--msg-->", "Wrong username or password."), 401)
        fails.pop(ip, None)
        monitor.log(f"login from {ip}")
        r = RedirectResponse("/", 303)
        r.set_cookie(COOKIE, S.make(username), max_age=SESSION_TTL, httponly=True, secure=True, samesite="strict")
        return r

    @app.post("/logout")
    def logout(request: Request):
        s = session(request); check_csrf(request, s)
        r = JSONResponse({"ok": True}); r.delete_cookie(COOKIE)
        return r

    # ---------------------------------------------------------------- pages + api
    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        if not S.read(request.cookies.get(COOKIE, "")):
            return RedirectResponse("/login", 303)
        return page("index.html")

    @app.get("/api/status")
    def status(request: Request):
        s = session(request)
        return {**monitor.status(), "csrf": s["csrf"], "events": list(monitor.events)[-30:], "time": time.time()}

    @app.post("/api/{action}")
    def act(action: str, request: Request):
        s = session(request); check_csrf(request, s)
        if action == "arm":
            monitor.arm()
        elif action == "disarm":
            monitor.disarm()
        elif action == "press":
            if not monitor.manual_press():
                raise HTTPException(409, "robot busy")
            monitor.log("manual press requested from dashboard", "action")
        else:
            raise HTTPException(404)
        return {"ok": True}

    def jpeg(overlay=True):
        f = robot.frame()
        if f is None:
            return None
        f = rotate(f, rotate_how).copy()
        if overlay:
            st = monitor.status()
            txt = f"{st['state'].upper()}  ({st['raw']} {st['confidence']:.2f})  mode: {st['mode']}"
            cv2.rectangle(f, (0, 0), (f.shape[1], 28), (0, 0, 0), -1)
            col = (80, 220, 80) if st["state"] == "on" else (60, 160, 255) if st["state"] == "off" else (200, 200, 200)
            cv2.putText(f, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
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
            while True:
                b = jpeg()
                if b:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n"
                time.sleep(0.2)          # 5 fps is plenty and keeps the Pi cool
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app
