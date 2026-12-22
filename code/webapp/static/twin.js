// Evin's 3D twin: the MuJoCo scene (sim/scene.xml + the CAD meshes) simulated in the browser with
// MuJoCo WebAssembly and drawn with three.js. Play with skills here, mirror the real robot, or send
// a pose you tried here to the real arm.
import * as THREE from "/static/vendor/three.module.min.js";
import { OrbitControls } from "/static/vendor/OrbitControls.js";
import loadMujoco from "/static/vendor/mujoco.js";
import { get, post, setCsrf, toast } from "/static/api.js";
import { makeKinematics } from "/static/ik.js";

const $ = (id) => document.getElementById(id);
const D2R = Math.PI / 180, R2D = 180 / Math.PI;
const HOME_DEG = [0, 128, -98, -58, 0, 0], NJ = 6;
const LEVER_UP = 18 * D2R, LEVER_DOWN = -12 * D2R, LATCH_AT = -8 * D2R;
const CUBES = ["cube_red", "cube_yellow", "cube_teal"];
const OBJ = { BODY: 1, JOINT: 3, GEOM: 5, SITE: 6, CAMERA: 7 };

let mj, m, d, K, info, S;               // mujoco module, model, data, kinematics, /api/info, skill cfg
let cooking = false, busy = false, stopFlag = false, mirror = false, holding = null;
const ctrl = new Float64Array(NJ);
const frameWaiters = [];
const nextFrame = () => new Promise((r) => frameWaiters.push(r));
const status = (t) => ($("status").textContent = t);

// ------------------------------------------------------------------ loading
async function loadScene() {
  mj = await loadMujoco();
  const { files } = await get("/twin/files.json");
  mj.FS.mkdir("/s");
  for (const dir of new Set(files.map((f) => f.split("/").slice(0, -1).join("/")).filter(Boolean)))
    dir.split("/").reduce((acc, part) => { const p = `${acc}/${part}`; try { mj.FS.mkdir(p); } catch (e) {} return p; }, "/s");
  await Promise.all(files.map(async (f) => {
    const r = await fetch(`/twin/f/${f}`, { credentials: "same-origin" });
    if (!r.ok) throw new Error(`${f}: ${r.status}`);
    mj.FS.writeFile(`/s/${f}`, new Uint8Array(await r.arrayBuffer()));
  }));
  m = mj.MjModel.from_xml_path("/s/scene.xml");
  d = new mj.MjData(m);
  mj.mj_resetDataKeyframe(m, d, 0);
  for (let i = 0; i < NJ; i++) ctrl[i] = d.ctrl[i];
  setCooker(false);
  mj.mj_forward(m, d);
}
const id = (type, name) => mj.mj_name2id(m, type, name);
const qadr = (joint) => m.jnt_qposadr[id(OBJ.JOINT, joint)];

// ------------------------------------------------------------------ the rice cooker's latch
function setCooker(on) {
  cooking = on;
  const set = (g, rgba) => { const i = id(OBJ.GEOM, g); for (let k = 0; k < 4; k++) m.geom_rgba[4 * i + k] = rgba[k]; };
  set("light_cook", on ? [1, 0.1, 0.1, 1] : [0.3, 0.05, 0.05, 1]);
  set("light_warm", on ? [0.3, 0.22, 0.05, 1] : [1, 0.7, 0.1, 1]);
  m.qpos_spring[qadr("lever_hinge")] = on ? LEVER_DOWN : LEVER_UP;
  $("cook-dot").className = `dot ${on ? "on" : "off"}`;
  $("cook-txt").textContent = `cooker: ${on ? "COOKING" : "WARM (switch is off)"}`;
}

function trip() {           // a false OFF: the latch lets go and the lever springs up
  setCooker(false);
  d.qpos[qadr("lever_hinge")] = LEVER_UP;
  d.qvel[m.jnt_dofadr[id(OBJ.JOINT, "lever_hinge")]] = 0;
  mj.mj_forward(m, d);
}

// ------------------------------------------------------------------ three.js scene from the MuJoCo model
let renderer, camera, scene, controls, headRenderer, headCam;
const visuals = [];          // { obj, geom, dyn } – dyn: colour can change (cooker lights)
const pickables = [];

function geomObject(i) {
  const type = m.geom_type[i], s = m.geom_size.subarray(3 * i, 3 * i + 3);
  let geo;
  switch (type) {
    case 0: geo = new THREE.PlaneGeometry(2 * (s[0] || 1), 2 * (s[1] || 1)); break;
    case 2: geo = new THREE.SphereGeometry(s[0], 20, 14); break;
    case 3: geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 6, 16).rotateX(Math.PI / 2); break;
    case 4: geo = new THREE.SphereGeometry(1, 20, 14).scale(s[0], s[1], s[2]); break;
    case 5: geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 40).rotateX(Math.PI / 2); break;
    case 6: geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]); break;
    case 7: {
      const mid = m.geom_dataid[i], va = Number(m.mesh_vertadr[mid]), vn = Number(m.mesh_vertnum[mid]);
      const fa = Number(m.mesh_faceadr[mid]), fn = Number(m.mesh_facenum[mid]);
      geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(m.mesh_vert.subarray(3 * va, 3 * (va + vn))), 3));
      geo.setIndex(Array.from(m.mesh_face.subarray(3 * fa, 3 * (fa + fn))));
      geo = geo.toNonIndexed();
      break;
    }
    default: return null;
  }
  geo.computeVertexNormals();
  const mat = m.geom_matid[i];
  const rgba = mat >= 0 ? m.mat_rgba.subarray(4 * mat, 4 * mat + 4) : m.geom_rgba.subarray(4 * i, 4 * i + 4);
  const material = new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]), roughness: 0.65, metalness: 0.0 });
  material.color.convertSRGBToLinear();
  if (mat >= 0 && type === 6) {                  // ArUco tags: show the texture on the box
    const roles = m.mat_texid.length / m.nmat;
    let tex = -1;
    for (let r = 0; r < roles; r++) if (m.mat_texid[mat * roles + r] >= 0) tex = m.mat_texid[mat * roles + r];
    if (tex >= 0) material.map = mujocoTexture(tex), material.color.set(0xffffff);
  }
  if (type === 0) { material.color.set(0xeadfcd); material.roughness = 0.9; }
  const obj = new THREE.Mesh(geo, material);
  obj.castShadow = type !== 0; obj.receiveShadow = true;
  return obj;
}

function mujocoTexture(t) {
  const w = Number(m.tex_width[t]), h = Number(m.tex_height[t]), c = Number(m.tex_nchannel[t]), a = Number(m.tex_adr[t]);
  const px = new Uint8Array(w * h * 4);
  for (let k = 0; k < w * h; k++) {
    for (let ch = 0; ch < 3; ch++) px[4 * k + ch] = m.tex_data[a + c * k + Math.min(ch, c - 1)];
    px[4 * k + 3] = 255;
  }
  const tx = new THREE.DataTexture(px, w, h, THREE.RGBAFormat);
  tx.flipY = true; tx.magFilter = THREE.NearestFilter; tx.colorSpace = THREE.SRGBColorSpace; tx.needsUpdate = true;
  return tx;
}

function buildThree() {
  const view = $("view");
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.className = "main";
  view.prepend(renderer.domElement);
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf7efe2);
  camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
  camera.up.set(0, 0, 1);
  camera.position.set(0.55, -0.45, 0.42);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0.06, 0.04, 0.07); controls.enableDamping = true; controls.update();

  scene.add(new THREE.HemisphereLight(0xfff6e8, 0x8a8170, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.4, -0.3, 0.9); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -0.4, right: 0.4, top: 0.4, bottom: -0.4, near: 0.1, far: 2 });
  sun.shadow.bias = -0.0005;
  scene.add(sun);
  const grid = new THREE.GridHelper(1, 20, 0xd8ccb8, 0xe2d7c4); grid.rotateX(Math.PI / 2); grid.position.z = 0.0005;
  scene.add(grid);

  const lightGeoms = new Set([id(OBJ.GEOM, "light_cook"), id(OBJ.GEOM, "light_warm")]);
  for (let i = 0; i < m.ngeom; i++) {
    if (m.geom_group[i] >= 3 || m.geom_rgba[4 * i + 3] === 0) continue;     // collision-only geoms
    const obj = geomObject(i);
    if (!obj) continue;
    obj.userData.body = mj.mj_id2name(m, OBJ.BODY, m.geom_bodyid[i]);
    scene.add(obj);
    visuals.push({ obj, geom: i, dyn: lightGeoms.has(i) });
    if (CUBES.includes(obj.userData.body) || m.geom_type[i] === 0 || obj.userData.body === "tray") pickables.push(obj);
  }

  headRenderer = new THREE.WebGLRenderer({ canvas: $("headcam"), antialias: true });
  headCam = new THREE.PerspectiveCamera(m.cam_fovy[id(OBJ.CAMERA, "head")], 4 / 3, 0.005, 5);

  const resize = () => {
    const r = view.getBoundingClientRect();
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(view); resize();
  renderer.domElement.addEventListener("pointerdown", onPointerDown);
  renderer.domElement.addEventListener("pointerup", onPointerUp);
  $("loading").remove();
}

const M4 = new THREE.Matrix4();
function poseFrom(obj, pos, mat, k) {
  M4.set(mat[9 * k], mat[9 * k + 1], mat[9 * k + 2], 0, mat[9 * k + 3], mat[9 * k + 4], mat[9 * k + 5], 0,
         mat[9 * k + 6], mat[9 * k + 7], mat[9 * k + 8], 0, 0, 0, 0, 1);
  obj.position.set(pos[3 * k], pos[3 * k + 1], pos[3 * k + 2]);
  obj.quaternion.setFromRotationMatrix(M4);
}

function draw() {
  const gx = d.geom_xpos, gm = d.geom_xmat;
  for (const v of visuals) {
    poseFrom(v.obj, gx, gm, v.geom);
    if (v.dyn) v.obj.material.color.setRGB(m.geom_rgba[4 * v.geom], m.geom_rgba[4 * v.geom + 1], m.geom_rgba[4 * v.geom + 2], THREE.SRGBColorSpace);
  }
  controls.update();
  renderer.render(scene, camera);
  poseFrom(headCam, d.cam_xpos, d.cam_xmat, id(OBJ.CAMERA, "head"));
  headRenderer.render(scene, headCam);
}

// ------------------------------------------------------------------ physics loop
let lastT = 0, simTime = 0;          // motions are timed in simulation seconds, so a slow
const now = () => simTime;            // computer just plays them slower instead of skipping
const leverAdr = () => qadr("lever_hinge");
function loop(t) {
  const dt = Math.min((t - lastT) / 1000 || 0, 0.05); lastT = t;
  const h = (m.opt && m.opt.timestep) || 0.002;
  for (let i = 0; i < NJ; i++) d.ctrl[i] = ctrl[i];
  for (let n = Math.round(dt / h); n > 0; n--) {
    mj.mj_step(m, d); simTime += h;
    if (!cooking && d.qpos[leverAdr()] < LATCH_AT) setCooker(true);
  }
  draw();
  if (!busy) syncSliders();
  frameWaiters.splice(0).forEach((r) => r());
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------ motion primitives (like evin/robot.py)
const gripRad = (open) => K.G.GRIP_CLOSED_RAD + (K.G.GRIP_OPEN_RAD - K.G.GRIP_CLOSED_RAD) * open;
function clamp(q) { return q.map((v, i) => Math.max(K.LIM[i][0], Math.min(K.LIM[i][1], v))); }
const check = () => { if (stopFlag) throw new Error("stopped"); };
async function wait(s) { const t0 = now(); while (now() - t0 < s) { check(); await nextFrame(); } }

async function moveJoints(target, speed = 90 * D2R, settle = 0.2) {
  const q0 = Array.from(ctrl), q1 = clamp(target);
  const dur = Math.max(0.05, Math.max(...q1.map((v, i) => Math.abs(v - q0[i]))) / speed);
  const t0 = now();
  for (;;) {
    check();
    const t = Math.min(1, (now() - t0) / dur), s = 0.5 - 0.5 * Math.cos(Math.PI * t);
    for (let i = 0; i < NJ; i++) ctrl[i] = q0[i] + (q1[i] - q0[i]) * s;
    if (t >= 1) break;
    await nextFrame();
  }
  await wait(settle);
}
const armTo = (q, speed, settle) => moveJoints([...q, ...Array.from(ctrl).slice(q.length)], speed, settle);
async function moveLine(p0, p1, pitch = -Math.PI / 2, speed = 0.04, tool = undefined, twist = 0) {
  const dist = Math.hypot(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]), t0 = now();
  for (;;) {
    check();
    const t = Math.min(1, (now() - t0) / Math.max(dist / speed, 0.05));
    const q = K.ik(p0.map((v, i) => v + (p1[i] - v) * t), pitch, true, tool, twist);
    for (let i = 0; i < NJ - 1; i++) ctrl[i] = q[i];
    if (t >= 1) break;
    await nextFrame();
  }
}
async function gripper(open) { const q = Array.from(ctrl); q[NJ - 1] = gripRad(open); await moveJoints(q, 1.6, 0.3); }   // slow squeeze, like the robot

// ------------------------------------------------------------------ skills (same recipes as evin/skills.py, with
// ground truth positions instead of the camera – the real skills run on the robot / --sim server)
const bodyPos = (name) => { const b = id(OBJ.BODY, name); return Array.from(d.xpos.subarray(3 * b, 3 * b + 3)); };
const bodyYaw = (name) => { const b = id(OBJ.BODY, name); return Math.atan2(d.xmat[9 * b + 3], d.xmat[9 * b]); };
const pitchDown = () => S.grasp_pitch_deg * D2R;
const add = (p, dz) => [p[0], p[1], p[2] + dz];

async function goAbove(g, h, twist = 0) {
  const high = add(g, Math.max(h, S.safe_height_m)), above = add(g, h);
  let q; try { q = K.ik(high, pitchDown(), true, undefined, twist); } catch (e) { q = K.ikBest(high, twist); }
  await armTo(q, holding ? 45 * D2R : undefined);       // carry gently
  try { await moveLine(high, above, pitchDown(), 0.06, undefined, twist); } catch (e) { if (e.message === "stopped") throw e; await armTo(K.ikBest(above, twist)); }
  return above;
}
async function vertical(p0, p1, twist = 0) {
  try { await moveLine(p0, p1, pitchDown(), 0.03, undefined, twist); } catch (e) { if (e.message === "stopped") throw e; await armTo(K.ikBest(p1, twist), undefined, 0.2); }
}
async function pick(name) {
  const p = bodyPos(name), g = [p[0], p[1], S.grasp_z_m];
  const twist = K.twistFor(g, bodyYaw(name));                  // turn the head to line the bill up with the block
  const above = await goAbove(g, S.approach_m, twist);
  await gripper(1); await vertical(above, g, twist); await gripper(0); await vertical(g, above, twist);
  holding = name;
}
async function place(p) {
  const g = [p[0], p[1], S.grasp_z_m + S.place_lift_m];
  const above = await goAbove(g, S.approach_m);
  await vertical(above, g); await gripper(1);
  const r = Math.hypot(g[0], g[1]), g2 = [g[0] + 0.006 * g[0] / r, g[1] + 0.006 * g[1] / r, g[2]];
  try { await moveLine(g, g2, pitchDown(), 0.02); await vertical(g2, add(g2, S.approach_m)); }   // slide the bill off first
  catch (e) { if (e.message === "stopped") throw e; await vertical(g, above); }
  await gripper(0.3);
  holding = null;
}
const trayPoint = (slot = 0) => {          // same targets as the robot's tidy_up: side by side across the reach
  const p = add(bodyPos("tray"), 0.012), k = Math.floor((slot + 1) / 2) * (slot % 2 ? -1 : 1), r = Math.hypot(p[0], p[1]);
  const w = (info.targets?.tray?.slot_m ?? 0.032) * k;
  return [p[0] - w * p[1] / r, p[1] + w * p[0] / r, p[2]];
};
const inTray = (c) => {
  const p = bodyPos(c), t = bodyPos("tray"), a = bodyYaw("tray"), x = p[0] - t[0], y = p[1] - t[1];
  return Math.abs(x * Math.cos(a) + y * Math.sin(a)) < 0.052 && Math.abs(y * Math.cos(a) - x * Math.sin(a)) < 0.052;
};

let pressPoint = null;      // taught like scripts/teach.py: lower the bill tip onto the lever until it gives
async function teachPress(sw, pitch) {
  const s = id(OBJ.SITE, "lever_tip"), tip = Array.from(d.site_xpos.subarray(3 * s, 3 * s + 3)), hinge = bodyPos("lever");
  const ux = tip[0] - hinge[0], uy = tip[1] - hinge[1], n = Math.hypot(ux, uy);
  const PRESS = K.G.PRESS;
  let p = [tip[0] + 0.004 * ux / n, tip[1] + 0.004 * uy / n, tip[2] + 0.04];
  await armTo(K.ik(p, pitch, true, PRESS));
  const a0 = d.qpos[qadr("lever_hinge")];
  while (d.qpos[qadr("lever_hinge")] > a0 - 0.5 * D2R && p[2] > tip[2] - 0.03) {
    p = [p[0], p[1], p[2] - 0.001];
    const q = K.ik(p, pitch, true, PRESS); for (let i = 0; i < 4; i++) ctrl[i] = q[i];
    await wait(0.04);
  }
  const top = add(p, 0.04); await moveLine(p, top, pitch, 0.04, PRESS);
  return p;
}

async function pressCooker() {
  const sw = info.switches.cooker, pitch = sw.pitch_deg * D2R;
  const observe = sw.observe_pose_deg.slice(0, NJ - 1).map((v) => v * D2R);
  await armTo(observe, undefined, 0.3);
  await gripper(sw.gripper ?? 1);                 // beak open: the rigid upper bill presses
  if (!pressPoint) pressPoint = await teachPress(sw, pitch);
  const P = pressPoint, A = add(P, sw.approach_m), Dn = add(P, -sw.depth_m), PRESS = K.G.PRESS;
  await armTo(K.ik(A, pitch, true, PRESS));
  await moveLine(A, Dn, pitch, 0.02, PRESS); await wait(0.4); await moveLine(Dn, A, pitch, 0.04, PRESS);
  await armTo(observe, undefined, 0.3);
}

async function wave() {
  const up = [0, 105, -75, -20, 0].map((v) => v * D2R);
  await armTo(up);
  for (const a of [22, -22, 22, -22, 0]) await armTo([-a * 0.3 * D2R, up[1], up[2], up[3], a * D2R], 120 * D2R, 0.05);
  await gripper(1); await gripper(0.2);
}

const SKILLS = {
  home: () => moveJoints(HOME_DEG.map((v) => v * D2R)),
  wave,
  tidy: async () => {
    if (holding) await place(trayPoint());
    // like evin/skills.py tidy_up: keep going (up to 6 tries) – a cube that slips gets picked again
    for (let tries = 0; tries < 6; tries++) {
      const left = CUBES.filter((c) => !inTray(c));
      if (!left.length) break;
      left.sort((a, b) => Math.hypot(...bodyPos(a).slice(0, 2)) - Math.hypot(...bodyPos(b).slice(0, 2)));
      await pick(left[0]); await place(trayPoint(CUBES.filter(inTray).length));
    }
    await moveJoints(HOME_DEG.map((v) => v * D2R));
  },
  press: pressCooker,
};

async function run(name, fn) {
  if (busy) { toast("busy – press STOP first"); return; }
  if (mirror) setMirror(false);
  busy = true; stopFlag = false; status(`${name}…`);
  try { await fn(); status(`${name}: done`); }
  catch (e) { status(`${name}: ${e.message}`); if (e.message !== "stopped") toast("⚠ " + e.message); }
  finally { busy = false; }
}

// ------------------------------------------------------------------ click to pick / place
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
let downAt = null;
function onPointerDown(e) { downAt = [e.clientX, e.clientY]; }
function onPointerUp(e) {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;   // was a drag
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObjects(pickables, false)[0];
  if (!hit) return;
  const body = hit.object.userData.body;
  if (CUBES.includes(body)) {
    if (holding) { toast("already holding one – click the desk or tray to put it down"); return; }
    run(`pick ${body.slice(5)}`, async () => { await pick(body); });
  } else if (holding) {
    const p = body === "tray" ? trayPoint() : [hit.point.x, hit.point.y, 0];
    run(`place ${holding.slice(5)}`, () => place(p));
  }
}

// ------------------------------------------------------------------ joint sliders
function buildSliders() {
  info.joints.forEach((j, i) => {
    const out = document.createElement("output");
    const r = Object.assign(document.createElement("input"), { type: "range", id: `t${i}`, step: 1,
      min: Math.round(K.LIM[i][0] * R2D), max: Math.round(K.LIM[i][1] * R2D) });
    r.addEventListener("input", () => {
      if (busy) return;
      if (mirror) setMirror(false);
      ctrl[i] = +r.value * D2R; out.value = r.value;
    });
    const lab = Object.assign(document.createElement("label"), { htmlFor: `t${i}`, textContent: j.replace("_", " ") });
    $("jog").append(lab, r, out);
  });
}
function syncSliders() {
  for (let i = 0; i < NJ; i++) {
    const r = $(`t${i}`); if (!r || document.activeElement === r) continue;
    const v = Math.round(ctrl[i] * R2D); if (+r.value !== v) { r.value = v; r.nextSibling.value = v; }
  }
}

// ------------------------------------------------------------------ the real robot
let mirrorTimer = null;
function setMirror(on) {
  mirror = on;
  $("b-mirror").textContent = `Mirror Evin: ${on ? "on" : "off"}`;
  $("b-mirror").classList.toggle("on", on);
  clearInterval(mirrorTimer);
  if (on) {
    stopFlag = true;
    mirrorTimer = setInterval(async () => {
      try { const st = await get("/api/status"); st.q_deg.forEach((v, i) => (ctrl[i] = v * D2R)); setCsrf(st.csrf); }
      catch (e) { setMirror(false); toast("lost the robot"); }
    }, 200);
  }
}

function shuffle() {
  const tray = bodyPos("tray");
  const spots = [];
  for (const c of CUBES) {
    let p;
    for (let k = 0; k < 200; k++) {
      const r = 0.10 + Math.random() * 0.09, a = (-55 + Math.random() * 130) * D2R;
      p = [r * Math.cos(a), r * Math.sin(a)];
      const farTray = Math.hypot(p[0] - tray[0], p[1] - tray[1]) > 0.075;
      const farOthers = spots.every((s) => Math.hypot(p[0] - s[0], p[1] - s[1]) > 0.045);
      const farCooker = Math.hypot(p[0] + 0.03, p[1] - 0.255) > 0.15;
      if (farTray && farOthers && farCooker) break;
    }
    spots.push(p);
    const ja = m.body_jntadr[id(OBJ.BODY, c)], qa = m.jnt_qposadr[ja], va = m.jnt_dofadr[ja];
    const yaw = (Math.random() - 0.5) * Math.PI / 2;
    d.qpos.set([p[0], p[1], 0.012, Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], qa);
    for (let k = 0; k < 6; k++) d.qvel[va + k] = 0;
  }
  holding = null;
  mj.mj_forward(m, d);
}

// ------------------------------------------------------------------ start
async function main() {
  const st = await get("/api/status"); setCsrf(st.csrf);
  info = await get("/api/info"); S = info.skill_cfg;
  K = makeKinematics(info.geometry); K.G = info.geometry;
  try { await loadScene(); } catch (e) { $("loading").textContent = `Couldn't load the simulation: ${e.message}`; status("error"); throw e; }
  buildThree(); buildSliders();
  status(`ready · ${info.mode === "sim" ? "server is in sim mode" : "real robot connected"}`);
  $("b-home").onclick = () => run("home", SKILLS.home);
  $("b-wave").onclick = () => run("wave", SKILLS.wave);
  $("b-tidy").onclick = () => run("tidy up", SKILLS.tidy);
  $("b-press").onclick = () => run("press cooker", SKILLS.press);
  $("b-trip").onclick = trip;
  $("b-shuffle").onclick = () => { if (!busy) shuffle(); };
  $("b-reset").onclick = () => { stopFlag = true; mj.mj_resetDataKeyframe(m, d, 0); for (let i = 0; i < NJ; i++) ctrl[i] = d.ctrl[i]; holding = null; setCooker(false); mj.mj_forward(m, d); };
  $("b-mirror").onclick = () => setMirror(!mirror);
  $("b-send").onclick = async () => {
    try { await post("/api/skill/goto", { q_deg: Array.from(ctrl, (v) => Math.round(v * R2D * 10) / 10) }); toast("sent – Evin is moving"); }
    catch (e) { toast("⚠ " + e.message); }
  };
  $("stop").onclick = async () => { stopFlag = true; try { await post("/api/stop"); } catch (e) {} toast("stopped"); };
  window.evinTwin = { K, d, m, mj, ctrl, qadr, goAbove, vertical, gripper, run, SKILLS, bodyPos, inTray, get cooking() { return cooking; }, get busy() { return busy; }, setCooker, trip, pick, place, trayPoint };
  requestAnimationFrame(loop);
}
main();
