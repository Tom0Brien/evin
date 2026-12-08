#!/usr/bin/env bash
# Download the browser libraries the 3D twin needs into webapp/static/vendor (served by the Pi
# itself, so the dashboard works offline and the CSP can stay 'self'-only).
#   three.js 0.170.0 (+ OrbitControls)  and  MuJoCo WebAssembly 4.1.0 (same version as the Python sim)
set -euo pipefail
cd "$(dirname "$0")/../webapp/static"
mkdir -p vendor && cd vendor
CDN=https://cdn.jsdelivr.net/npm
curl -fsSL -o three.module.min.js  "$CDN/three@0.170.0/build/three.module.min.js"
curl -fsSL "$CDN/three@0.170.0/examples/jsm/controls/OrbitControls.js" | sed "s#from 'three'#from './three.module.min.js'#" > OrbitControls.js
curl -fsSL -o mujoco.js   "$CDN/@mujoco/mujoco@4.1.0/mujoco.js"
curl -fsSL -o mujoco.wasm "$CDN/@mujoco/mujoco@4.1.0/mujoco.wasm"
ls -la
echo "done - restart Evin and open /twin"
