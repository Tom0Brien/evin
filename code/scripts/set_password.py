"""Set the dashboard login (stores only a salted scrypt hash) and a fresh session secret.

    python scripts/set_password.py            # prompts; use 12+ characters
"""
import getpass, os, secrets, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ricebot import config
from webapp.app import hash_password

cfg = config.load()
user = input(f"username [{cfg['web']['username']}]: ").strip() or cfg["web"]["username"]
pw = getpass.getpass("password (12+ chars): ")
if len(pw) < 12 or pw != getpass.getpass("again: "):
    sys.exit("passwords too short or don't match")
cfg["web"].update(username=user, password_hash=hash_password(pw), session_secret=secrets.token_urlsafe(32))
config.save(cfg)
print("saved (existing sessions are now logged out)")
