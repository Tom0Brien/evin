// JavaScript port of evin/kinematics.py (same geometry.json), used by the 3D twin.
export function makeKinematics(G) {
  const { BASE_Z, SH_Z, L1, L2, TWIST_Z } = G;
  const TCP = G.TCP, SH = BASE_Z + SH_Z;
  const LIM = G.joints.map((j) => G.limits_deg[j].map((d) => (d * Math.PI) / 180));

  // a head point after the head has twisted, seen from the wrist
  const twisted = (t, a) => [t[0], t[1] * Math.cos(a) - t[2] * Math.sin(a), t[1] * Math.sin(a) + t[2] * Math.cos(a) + TWIST_Z];

  function ik(p, pitch = -Math.PI / 2, elbowUp = true, point = TCP, twist = 0) {   // point: on the head (default TCP)
    const [x, y, z] = p, tool = twisted(point, twist), r2 = x * x + y * y - tool[1] ** 2;
    if (r2 < 1e-8) throw new Error("target on the base axis");
    const r = Math.sqrt(r2);
    let q0 = Math.atan2(y, x) - Math.atan2(tool[1], r);
    q0 = q0 - 2 * Math.PI * Math.round(q0 / (2 * Math.PI));
    const h = z - SH, c = Math.cos(pitch), s = Math.sin(pitch);
    const wr = r - tool[0] * c + tool[2] * s, wh = h - tool[0] * s - tool[2] * c;
    const c2 = (wr * wr + wh * wh - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    if (Math.abs(c2) > 1) throw new Error(`out of reach (${Math.round(Math.hypot(wr, wh) * 1000)} mm, max ${Math.round((L1 + L2) * 1000)})`);
    const q2 = elbowUp ? -Math.acos(c2) : Math.acos(c2);
    const q1 = Math.atan2(wh, wr) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
    const q = [q0, q1, q2, pitch - q1 - q2, twist];
    q.forEach((v, i) => { if (v < LIM[i][0] - 1e-6 || v > LIM[i][1] + 1e-6) throw new Error("outside joint limits"); });
    return q;
  }
  function ikBest(p, twist = 0, pitches = [-90, -85, -80, -75, -60, -45, -30, 0]) {
    let last;
    for (const d of pitches) { try { return ik(p, (d * Math.PI) / 180, true, TCP, twist); } catch (e) { last = e; } }
    throw last;
  }
  function twistFor(p, yaw, period = Math.PI / 2) {   // like kinematics.twist_for: line the bill up with a block turned by yaw
    const a = Math.atan2(p[1], p[0]), d = Math.max(Math.hypot(p[0], p[1]), 1e-6);
    let q0 = a, t = 0;
    for (let i = 0; i < 8; i++) {
      t = q0 - yaw; t -= period * Math.round(t / period);
      q0 = a - Math.asin(Math.max(-1, Math.min(1, (-TCP[2] * Math.sin(t)) / d)));
    }
    return Math.max(LIM[4][0], Math.min(LIM[4][1], t));
  }
  function tcp(q) {          // forward kinematics of the TCP
    const [q0, a1, q2, q3, q4] = q, a2 = a1 + q2, a3 = a2 + q3, t = twisted(TCP, q4);
    const r = L1 * Math.cos(a1) + L2 * Math.cos(a2) + t[0] * Math.cos(a3) - t[2] * Math.sin(a3);
    const z = SH + L1 * Math.sin(a1) + L2 * Math.sin(a2) + t[0] * Math.sin(a3) + t[2] * Math.cos(a3);
    return [r * Math.cos(q0) - t[1] * Math.sin(q0), r * Math.sin(q0) + t[1] * Math.cos(q0), z];
  }
  return { ik, ikBest, twistFor, tcp, LIM };
}
