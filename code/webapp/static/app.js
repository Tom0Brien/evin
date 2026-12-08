"use strict";
let csrf = "";
const $ = (id) => document.getElementById(id);

async function refresh() {
  try {
    const r = await fetch("/api/status", { credentials: "same-origin" });
    if (r.status === 401) { location.href = "/login"; return; }
    const s = await r.json();
    csrf = s.csrf;
    const st = $("state");
    st.textContent = s.state.toUpperCase();
    st.className = "state " + s.state + (s.mode === "alert" ? " alert" : "");
    $("mode").textContent = s.mode + (s.busy ? " (moving)" : "");
    $("raw").textContent = `${s.raw} · ${(s.confidence * 100).toFixed(0)}%`;
    $("armed").textContent = s.armed_minutes === null ? "not armed" : `${s.armed_minutes} min`;
    $("rec").textContent = s.recoveries;
    $("joints").textContent = s.joints_deg.join("°, ") + "°";
    const ol = $("events");
    ol.replaceChildren(...s.events.slice().reverse().map((e) => {
      const li = document.createElement("li");
      li.className = e.level;
      li.textContent = `${new Date(e.t * 1000).toLocaleTimeString()}  ${e.msg}`;   // textContent: no HTML injection
      return li;
    }));
  } catch (e) { /* offline: keep last view */ }
}

async function post(action, confirmText) {
  if (confirmText && !confirm(confirmText)) return;
  const r = await fetch("/api/" + action, { method: "POST", credentials: "same-origin",
                                            headers: { "X-CSRF-Token": csrf } });
  if (!r.ok) alert(`${action} failed: ${r.status}`);
  refresh();
}

$("arm").addEventListener("click", () => post("arm"));
$("disarm").addEventListener("click", () => post("disarm"));
$("press").addEventListener("click", () => post("press", "Move the arm and press the cooker switch now?"));
$("logout").addEventListener("click", async () => { await post("logout"); location.href = "/login"; });
// the MJPEG stream can stall on flaky Wi-Fi: reconnect it
$("cam").addEventListener("error", () => setTimeout(() => { $("cam").src = "/stream?" + Date.now(); }, 2000));
refresh();
setInterval(refresh, 1500);
