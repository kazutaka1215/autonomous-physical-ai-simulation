"""MuJoCo Franka Panda environment with deterministic manipulation skills.

The LLM planner (added later) never touches joint control: it only emits
skill calls such as {"skill": "grasp", "object": "red_cube"} which are
validated and executed here. State comes from simulator ground truth for
the MVP; vision can replace observe() later without changing skills.
"""
import numpy as np
import mujoco

HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
GRASP_HAND_Z = 0.135          # hand height so a 5cm cube sits between fingers
SAFE_Z = 0.35                 # travel height
WORKSPACE = {"x": (0.30, 0.65), "y": (-0.35, 0.35), "z": (0.05, 0.50)}

CUBES = {  # name -> (color rgba, default xy, target xy)
    "red_cube":   ("0.9 0.15 0.1 1",  (0.50, -0.05), (0.42, 0.26)),
    "blue_cube":  ("0.1 0.3 0.9 1",   (0.46, 0.10),  (0.55, 0.26)),
    "green_cube": ("0.15 0.75 0.25 1", (0.56, -0.16), (0.48, -0.28)),
}
TARGETS = {name: spec[2] for name, spec in CUBES.items()}


def _scene_xml():
    cubes, zones = "", ""
    for name, (rgba, (x, y), (tx, ty)) in CUBES.items():
        cubes += f"""
    <body name="{name}" pos="{x} {y} 0.025">
      <freejoint name="{name}_joint"/>
      <geom name="{name}_geom" type="box" size="0.025 0.025 0.025" mass="0.05"
            rgba="{rgba}" friction="1.2 0.05 0.01"/>
    </body>"""
        zones += f"""
    <geom name="{name}_zone" type="box" pos="{tx} {ty} 0.002"
          size="0.06 0.06 0.002" rgba="{rgba.split()[0]} {rgba.split()[1]} {rgba.split()[2]} 0.35"
          contype="0" conaffinity="0"/>"""
    return f"""
<mujoco model="panda sorting">
  <include file="panda.xml"/>
  <visual>
    <headlight diffuse="0.9 0.9 0.9" ambient="0.5 0.5 0.5" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global offwidth="1280" offheight="960"/>
  </visual>
  <worldbody>
    <light pos="0.5 -0.5 2" dir="-0.3 0.3 -1" directional="true"/>
    <light pos="-0.5 0.5 1.5"/>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.35 0.45 0.55 1"/>
    {zones}{cubes}
  </worldbody>
</mujoco>
"""


class RobotEnv:
    def __init__(self, cube_positions=None, record=False):
        # scene file must live beside panda.xml for mesh paths to resolve
        path = "models/franka_panda/scene_sort.xml"
        with open(path, "w") as f:
            f.write(_scene_xml())
        self.model = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        if cube_positions:
            for name, (x, y) in cube_positions.items():
                adr = self._cube_adr(name)
                self.data.qpos[adr:adr + 3] = [x, y, 0.025]
                self.data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        self.home_rot = self.data.xmat[self.model.body("hand").id].reshape(3, 3).copy()
        self.log = []
        self.record = record
        self.trajectory = []  # (t, hand xyz, {cube: xyz}, gripper) for video replay
        self.t = 0.0
        self.frame_callback = None
        self.frame_every = 17
        self._step_count = 0

    # ---------- state ----------
    def _cube_adr(self, name):
        return self.model.jnt_qposadr[self.model.joint(f"{name}_joint").id]

    def cube_pos(self, name):
        adr = self._cube_adr(name)
        return self.data.qpos[adr:adr + 3].copy()

    def hand_pos(self):
        return self.data.xpos[self.model.body("hand").id].copy()

    def observe(self):
        return {
            "hand": np.round(self.hand_pos(), 3).tolist(),
            "gripper_opening": round(float(np.mean(self.data.qpos[7:9])), 3),
            "cubes": {n: np.round(self.cube_pos(n), 3).tolist() for n in CUBES},
            "targets": {n: list(t) for n, t in TARGETS.items()},
        }

    def is_holding(self, name):
        """Cube lifted and close to the hand => grasp succeeded."""
        cube, hand = self.cube_pos(name), self.hand_pos()
        return bool(cube[2] > 0.12 and np.linalg.norm(cube[:2] - hand[:2]) < 0.06)

    def at_target(self, name, tol=0.07):
        cube = self.cube_pos(name)
        return bool(np.linalg.norm(cube[:2] - np.array(TARGETS[name])) < tol
                    and cube[2] < 0.06)

    # ---------- IK ----------
    def _solve_ik(self, target_pos, iters=300):
        data = mujoco.MjData(self.model)
        q = self.data.qpos[:7].copy()
        jacp = np.zeros((3, self.model.nv)); jacr = np.zeros((3, self.model.nv))
        hand = self.model.body("hand").id
        for _ in range(iters):
            data.qpos[:7] = q
            mujoco.mj_forward(self.model, data)
            pos_err = np.array(target_pos, float) - data.xpos[hand]
            R_err = self.home_rot @ data.xmat[hand].reshape(3, 3).T
            ang = np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1))
            if ang < 1e-6:
                rot_err = np.zeros(3)
            else:
                axis = np.array([R_err[2, 1] - R_err[1, 2],
                                 R_err[0, 2] - R_err[2, 0],
                                 R_err[1, 0] - R_err[0, 1]]) / (2 * np.sin(ang))
                rot_err = axis * ang
            err = np.concatenate([pos_err, rot_err])
            if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
                break
            mujoco.mj_jacBody(self.model, data, jacp, jacr, hand)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            dq += 0.002 * (HOME_Q - q)
            q = q + np.clip(dq, -0.1, 0.1)
            for i in range(7):
                lo, hi = self.model.jnt_range[i]
                if hi > lo:
                    q[i] = np.clip(q[i], lo, hi)
        return q

    def _step(self):
        mujoco.mj_step(self.model, self.data)
        self.t += self.model.opt.timestep
        self._step_count += 1
        if self.frame_callback and self._step_count % self.frame_every == 0:
            self.frame_callback(self)
        if self.record and int(round(self.t / self.model.opt.timestep)) % 10 == 0:
            self.trajectory.append({
                "t": round(self.t, 2),
                "hand": np.round(self.hand_pos(), 3).tolist(),
                "cubes": {n: np.round(self.cube_pos(n), 3).tolist() for n in CUBES},
                "gripper": round(float(np.mean(self.data.qpos[7:9])), 3),
            })

    # ---------- skills ----------
    def move_to(self, xyz, seconds=1.2, gripper=None):
        for axis, v in zip("xyz", xyz):
            lo, hi = WORKSPACE[axis]
            if not lo <= v <= hi:
                raise ValueError(f"target {axis}={v} outside workspace [{lo},{hi}]")
        q_goal = self._solve_ik(xyz)
        q_start = self.data.ctrl[:7].copy()
        g_start = self.data.ctrl[7]
        g_goal = g_start if gripper is None else gripper
        steps = int(seconds / self.model.opt.timestep)
        for s in range(steps):
            u = (s + 1) / steps
            u = u * u * (3 - 2 * u)
            self.data.ctrl[:7] = q_start + u * (q_goal - q_start)
            self.data.ctrl[7] = g_start + u * (g_goal - g_start)
            self._step()

    def open_gripper(self, seconds=0.6):
        self.move_to(self.hand_pos(), seconds=seconds, gripper=255)

    def close_gripper(self, seconds=0.8):
        self.move_to(self.hand_pos(), seconds=seconds, gripper=0)

    def grasp(self, name, offset=(0.0, 0.0)):
        """Approach, descend, close, lift. Returns True if holding after lift."""
        x, y, _ = self.cube_pos(name)
        x, y = x + offset[0], y + offset[1]
        self.move_to([x, y, SAFE_Z], 1.2, gripper=255)
        self.move_to([x, y, GRASP_HAND_Z], 1.2)
        self.close_gripper()
        self.move_to([x, y, SAFE_Z], 1.2)
        ok = self.is_holding(name)
        self.log.append({"skill": "grasp", "object": name, "offset": offset,
                         "holding": ok})
        return ok

    def place(self, name, xy=None):
        tx, ty = xy if xy is not None else TARGETS[name]
        self.move_to([tx, ty, SAFE_Z], 1.2)
        self.move_to([tx, ty, GRASP_HAND_Z + 0.01], 1.0)
        self.open_gripper()
        self.move_to([tx, ty, SAFE_Z], 1.0)
        ok = self.at_target(name)
        self.log.append({"skill": "place", "object": name, "at_target": ok})
        return ok

    def drop_cube(self, name):
        """Failure injection: open gripper mid-carry so the cube falls."""
        self.open_gripper(0.3)
        for _ in range(int(0.7 / self.model.opt.timestep)):
            self._step()
        self.log.append({"event": "dropped", "object": name,
                         "cube": np.round(self.cube_pos(name), 3).tolist()})
