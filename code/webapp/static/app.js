import { makeFace } from "/static/face.js";
import { get, post, setCsrf, toast } from "/static/api.js";

const $ = (id) => document.getElementById(id);
const face = makeFace($("face"));
const MOOD_EMOJI = { idle: "🙂", happy: "😊", focus: "🧐", surprised: "😮", sleepy: "😴", sad: "🥺", love: "🥰" };
let info, last, pickMode = false;

function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k.startsWith("on") ? e.addEventListener(k.slice(2), v) : (e[k] = v);
  e.append(...kids); return e;
}
async function act(path, body, ok) {
  try { await post(path, body); if (ok) toast(ok); refresh(); } catch (e) { toast("⚠ " + e.message); }
}

async function init() {
  const st = await get("/api/status"); setCsrf(st.csrf);
  info = await get("/api/info");
  $("mode").textContent = info.mode === "sim" ? "SIM" : "REAL";
  $("mode").classList.toggle("sim", info.mode === "sim");
  $("simtools").hidden = info.mode !== "sim";

  for (const m of info.moods) $("moods").append(h("button", { title: m, onclick: () => act(`/api/face/${m}`) }, MOOD_EMOJI[m] || m));

  for (const [name, hints] of Object.entries(info.skills)) {
    const sels = {};
    const box = h("div", { className: "skill" });
    for (const [arg, opts] of Object.entries(hints)) {
      if (!Array.isArray(opts)) continue;
      sels[arg] = h("select", { "ariaLabel": arg }, ...opts.map((o) => h("option", { value: o }, o)));
      box.append(sels[arg]);
    }
    const args = () => Object.fromEntries(Object.entries(sels).map(([k, s]) => [k, s.value]));
    box.prepend(h("button", { onclick: () => act(`/api/skill/${name}`, args(), `${name.replaceAll("_", " ")} started`) }, name.replaceAll("_", " ")));
    $("skills").append(box);
  }

  info.joints.forEach((j, i) => {
    const out = h("output", {}, "0");
    const r = h("input", { type: "range", min: info.limits_deg[i], max: info.limits_hi_deg[i], step: 1, value: 0, id: `j${i}`,
      oninput: () => (out.value = r.value) });
    $("jog").append(h("label", { htmlFor: `j${i}` }, j.replace("_", " ")), r, out);
  });
  syncJog(st);
  $("jog-sync").onclick = () => syncJog(last);
  $("jog-go").onclick = () => act("/api/skill/goto", { q_deg: info.joints.map((_, i) => +$(`j${i}`).value) }, "moving");
  $("grip-open").onclick = () => act("/api/skill/grip", { opening: 1 });
  $("grip-close").onclick = () => act("/api/skill/grip", { opening: 0 });
  $("stop").onclick = () => act("/api/stop", null, "stopped");
  $("trip").onclick = () => act("/api/sim/trip", null, "cooker tripped – watch Evin fix it (if armed)");
  $("logout").onclick = async () => { await post("/logout"); location.href = "/login"; };

  $("pickmode").onclick = () => { pickMode = !pickMode; $("pickmode").textContent = `Tap to pick: ${pickMode ? "on" : "off"}`;
    $("pickmode").classList.toggle("on", pickMode); $("cam").classList.toggle("pick", pickMode); };
  $("stream").addEventListener("click", (ev) => {
    if (!pickMode) return;
    const img = ev.currentTarget, rc = img.getBoundingClientRect();
    const nw = img.naturalWidth || info.camera.width, nh = img.naturalHeight || info.camera.height;
    const s = Math.min(rc.width / nw, rc.height / nh), ox = (rc.width - nw * s) / 2, oy = (rc.height - nh * s) / 2;
    const u = (ev.clientX - rc.left - ox) / s, v = (ev.clientY - rc.top - oy) / s;
    if (u < 0 || v < 0 || u > nw || v > nh) return;
    document.querySelectorAll(".cam .mark").forEach((m) => m.remove());
    const mk = h("div", { className: "mark" }); mk.style.left = `${ev.clientX - rc.left}px`; mk.style.top = `${ev.clientY - rc.top}px`;
    $("cam").append(mk); setTimeout(() => mk.remove(), 4000);
    act("/api/skill/pick_at_pixel", { u: Math.round(u), v: Math.round(v), target: $("pickdest").value }, "picking…");
  });
  render(st);
  setInterval(refresh, 1000);
}

function syncJog(st) {
  if (!st) return;
  st.cmd_deg.forEach((v, i) => { const r = $(`j${i}`); r.value = v; r.nextSibling.value = Math.round(v); });
}

async function refresh() {
  try { render(await get("/api/status")); } catch (e) { /* offline: keep last view */ }
}

function render(st) {
  last = st;
  face.set(st.face);
  $("task").textContent = st.task ? `busy: ${st.task.replaceAll("_", " ")}…` : "ready";
  const W = $("watchers");
  if (st.watchers.length) {
    W.replaceChildren(...st.watchers.map((w) => {
      const armed = w.mode !== "idle";
      return h("div", { className: "watch" },
        h("span", { className: `dot ${w.state}` }),
        h("div", { className: "grow" },
          h("div", { className: "name" }, `${w.name}: ${w.state.toUpperCase()}`),
          h("div", { className: `sub ${w.mode === "alert" ? "mode-alert" : ""}` },
            `${w.mode}${w.armed_minutes != null ? ` · ${w.armed_minutes} min` : ""} · net says ${w.raw} (${w.confidence}) · fixes: ${w.actions}`)),
        h("button", { className: armed ? "on" : "", onclick: () => act(`/api/watch/${w.name}/${armed ? "disarm" : "arm"}`) }, armed ? "Armed" : "Arm"));
    }));
  }
  if (st.cooker_on !== undefined) $("trip").textContent = `Trip the cooker (sim: ${st.cooker_on ? "COOKING" : "WARM"})`;
  $("events").replaceChildren(...st.events.slice().reverse().map((e) =>
    h("li", { className: e.level }, h("time", {}, new Date(e.t * 1000).toLocaleTimeString()), h("span", {}, e.msg))));
}

init();
