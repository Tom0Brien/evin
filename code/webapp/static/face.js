// Evin's eyes, drawn the same way as the OLED (evin/face.py) but in SVG.
// makeFace(svg) -> { set({mood, look}) }. Blinking and smooth glances happen here.
const NS = "http://www.w3.org/2000/svg";
export function makeFace(svg) {
  svg.setAttribute("viewBox", "0 0 128 64");
  const bg = document.createElementNS(NS, "rect");
  Object.entries({ x: 0, y: 0, width: 128, height: 64, rx: 14, class: "face-bg" }).forEach(([k, v]) => bg.setAttribute(k, v));
  svg.appendChild(bg);
  const g = document.createElementNS(NS, "g"); g.setAttribute("class", "eyes"); svg.appendChild(g);
  let target = { mood: "idle", look: [0, 0] }, look = [0, 0], blink = 0, nextBlink = performance.now() + 1500;

  function el(tag, attrs) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); g.appendChild(e); return e; }

  function draw() {
    g.replaceChildren();
    const m = target.mood;
    for (const side of [-1, 1]) {
      const cx = 64 + side * 30 + look[0] * 8, cy = 32 + look[1] * 6;
      if (m === "happy") {
        el("path", { d: `M ${cx - 18} ${cy + 8} Q ${cx} ${cy - 14} ${cx + 18} ${cy + 8}`, class: "stroke" });
      } else if (m === "love") {
        el("path", { d: `M ${cx} ${cy + 15} L ${cx - 17} ${cy - 2} A 8.5 8.5 0 0 1 ${cx} ${cy - 11} A 8.5 8.5 0 0 1 ${cx + 17} ${cy - 2} Z`, class: "heart" });
      } else if (m === "sleepy") {
        el("rect", { x: cx - 19, y: cy + 2, width: 38, height: 6, rx: 3 });
      } else {
        let w = 38, h = 44 * (1 - 0.9 * blink);
        if (m === "focus") h *= 0.5;
        if (m === "surprised") { w = 42; h = 50 * (1 - 0.9 * blink); }
        el("rect", { x: cx - w / 2, y: cy - h / 2, width: w, height: h, rx: Math.min(14, h / 2) });
        if (m === "sad") {
          const x0 = cx - w / 2 - 1, x1 = cx + w / 2 + 1, y0 = cy - h / 2 - 1;
          el("polygon", { points: `${x0},${y0} ${x1},${y0} ${side < 0 ? x1 : x0},${cy}`, class: "lid" });
        } else if (blink < 0.5 && m !== "focus") {
          el("circle", { cx: cx + 9, cy: cy - h / 2 + 10, r: 4, class: "lid" });
        }
      }
    }
  }
  function tick(t) {
    look = look.map((v, i) => v + (target.look[i] - v) * 0.15);
    if (t > nextBlink) {
      const ph = (t - nextBlink) / 180;
      blink = Math.sin(Math.min(ph, 1) * Math.PI);
      if (ph >= 1) { blink = 0; nextBlink = t + 2000 + Math.random() * 4000; }
    }
    draw();
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  return { set(st) { if (st) target = { mood: st.mood || "idle", look: st.look || [0, 0] }; } };
}
