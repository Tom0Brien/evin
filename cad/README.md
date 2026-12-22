# Evin's CAD

`design/` holds the design itself, one small text file per part (Partdown), plus `main.asm.txt`, which puts them together. It
is made with Claude's 3D Builds artifact: open the design there to see it, change it and export it again. The sizes are named
at the top of each part, for example `reach` in `upper_front.part.txt`.

| File in `design/` | Print file in `stl/` |
|---|---|
| `upper_front`, `upper_rear` | `neck_drive`, `neck_cable` |
| `forearm_tray`, `forearm_cover` | `forearm`, `forearm_cover` |
| `wrist`, `coupling` | same name |
| `head` (half 1, half 0) | `head_drive`, `head_cable` |
| `bill`, `beak` | `upper_bill`, `lower_bill` |
| `eye_ring`, `glint` | `eye`, `eye_glint` |
| `base`, `floor`, `turret`, `pin`, `button`, `cheek`, `fit_test` | same name |
| `servo`, `camera`, `adapter`, `roller`, `ballast`, `foot`, `stop_screw` | bought parts, in `cad/ref/` |

`assembly.json` gives, for each part in the robot, its link, colour, weight and a 3×4 matrix that takes its STL (mm, as it lies
on the print bed) into the link's frame. The link frames are the joints: x along the link, z up, y toward the cable side.

After changing a part: export its STL to `stl/`, update `assembly.json` if it moved or a size in `geometry_mm` changed, then

```bash
python sim/build_urdf.py && python sim/build_scene.py && python cad/verify.py
MUJOCO_GL=egl python sim/test_skills.py && python sim/stability.py
```

`pi_case.py` is separate, and builds the Pi's case with manifold3d.
