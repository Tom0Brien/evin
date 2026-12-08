import { makeFace } from "/static/face.js";
const face = makeFace(document.getElementById("face"));
const moods = ["idle", "happy", "idle", "surprised", "idle", "love"];
let i = 0;
setInterval(() => face.set({ mood: moods[i++ % moods.length], look: [Math.random() * 1.4 - 0.7, Math.random() * 0.8 - 0.4] }), 1800);
document.querySelector("input[name=password]").addEventListener("focus", () => face.set({ mood: "sleepy", look: [0, 0] }));
