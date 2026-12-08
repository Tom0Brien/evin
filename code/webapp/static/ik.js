// JavaScript port of evin/kinematics.py (same geometry.json), used by the 3D twin.
export function makeKinematics(G) {
  const { BASE_Z, SH_Z, L1, L2 } = G;
  const TCP = G.TCP, SH = BASE_Z + SH_Z;
  const LIM = G.joints.map((j) => G.limits_deg[j].map((d) => (d * Math.PI) / 180));

  function ik(p, pitch = -Math.PI / 2, elbowUp = true, tool = TCP) {   // tool: a point on the head (default TCP)
    const [x, y, z] = p, r = Math.hypot(x, y);
    if (r < 1e-4) throw new Error("target on the base axis");
    const q0 = Math.atan2(y, x), h = z - SH, c = Math.cos(pitch), s = Math.sin(pitch);
    const wr = r - tool[0] * c + tool[2] * s, wh = h - tool[0] * s - tool[2] * c;
    const c2 = (wr * wr + wh * wh - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    if (Math.abs(c2) > 1) throw new Error(`out of reach (${Math.round(Math.hypot(wr, wh) * 1000)} mm, max ${Math.round((L1 + L2) * 1000)})`);
    const q2 = elbowUp ? -Math.acos(c2) : Math.acos(c2);
    const q1 = Math.atan2(wh, wr) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
    const q = [q0, q1, q2, pitch - q1 - q2];
    q.forEach((v, i) => { if (v < LIM[i][0] - 1e-6 || v > LIM[i][1] + 1e-6) throw new Error("outside joint limits"); });
    return q;
  }
  function ikBest(p, pitches = [-90, -75, -60, -105, -45, -30, 0]) {
    let last;
    for (const d of pitches) { try { return ik(p, (d * Math.PI) / 180); } catch (e) { last = e; } }
    throw last;
  }
  function tcp(q) {          // forward kinematics of the TCP
    const [q0, q1, q2, q3] = q, a1 = q1, a2 = q1 + q2, a3 = q1 + q2 + q3;
    const r = L1 * Math.cos(a1) + L2 * Math.cos(a2) + TCP[0] * Math.cos(a3) - TCP[2] * Math.sin(a3);
    const z = SH + L1 * Math.sin(a1) + L2 * Math.sin(a2) + TCP[0] * Math.sin(a3) + TCP[2] * Math.cos(a3);
    return [r * Math.cos(q0), r * Math.sin(q0), z];
  }
  return { ik, ikBest, tcp, LIM };
}
