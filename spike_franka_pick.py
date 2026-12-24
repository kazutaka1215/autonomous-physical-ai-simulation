"""Feasibility spike: scripted Franka Panda pick-and-place in MuJoCo (no LLM yet).

Gate question: can we reliably grasp/lift/place a cube with position actuators
+ damped-least-squares IK on this CPU-only machine?
"""
import json, time
import numpy as np
import mujoco

SCENE = """
<mujoco model="panda pick spike">
  <include file="panda.xml"/>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.2 0.3 0.4 1"/>
    <geom name="target_zone" type="box" pos="0.45 0.28 0.002" size="0.07 0.07 0.002"
          rgba="0.1 0.4 0.9 0.5" contype="0" conaffinity="0"/>
    <body name="cube" pos="0.5 0 0.025">
      <freejoint name="cube_joint"/>
      <geom name="cube_geom" type="box" size="0.025 0.025 0.025" mass="0.05"
            rgba="0.9 0.15 0.1 1" friction="1.2 0.05 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""

HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
# hand-body z such that cube sits between fingers (tuned by trial)
GRASP_HAND_Z = 0.135


def solve_ik(model, q_init, target_pos, target_rot, iters=300):
    """Damped least squares IK for hand body position + orientation."""
    data = mujoco.MjData(model)
    q = q_init.copy()
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    hand = model.body("hand").id
    for _ in range(iters):
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        pos_err = target_pos - data.xpos[hand]
        # orientation error as rotation vector of R_target @ R_cur.T
        R_err = target_rot @ data.xmat[hand].reshape(3, 3).T
        cosang = np.clip((np.trace(R_err) - 1) / 2, -1, 1)
        ang = np.arccos(cosang)
        if ang < 1e-6:
            rot_err = np.zeros(3)
        else:
            axis = np.array([R_err[2,1]-R_err[1,2], R_err[0,2]-R_err[2,0],
                             R_err[1,0]-R_err[0,1]]) / (2*np.sin(ang))
            rot_err = axis * ang
        err = np.concatenate([pos_err, rot_err])
        if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, hand)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        lam = 1e-4
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
        # nullspace bias toward home posture
        dq += 0.002 * (HOME_Q - q)
        q = q + np.clip(dq, -0.1, 0.1)
        for i in range(7):
            lo, hi = model.jnt_range[i]
            if hi > lo:
                q[i] = np.clip(q[i], lo, hi)
    data.qpos[:7] = q
    mujoco.mj_forward(model, data)
    return q, float(np.linalg.norm(target_pos - data.xpos[hand]))


def run_trial(cube_xy, target_xy=(0.45, 0.28), verbose=False):
    with open("models/franka_panda/scene_pick.xml", "w") as f:
        f.write(SCENE)
    model = mujoco.MjModel.from_xml_path("models/franka_panda/scene_pick.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    # place cube
    adr = model.jnt_qposadr[model.joint("cube_joint").id]
    data.qpos[adr:adr + 3] = [cube_xy[0], cube_xy[1], 0.025]
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    home_rot = data.xmat[model.body("hand").id].reshape(3, 3).copy()
    log = []

    def move_to(hand_pos, seconds, gripper=None, label=""):
        q_goal, ik_err = solve_ik(model, data.qpos[:7].copy(),
                                  np.array(hand_pos, float), home_rot)
        q_start = data.ctrl[:7].copy()
        g_start = data.ctrl[7]
        g_goal = g_start if gripper is None else gripper
        steps = int(seconds / model.opt.timestep)
        for s in range(steps):
            t = (s + 1) / steps
            t = t * t * (3 - 2 * t)  # smoothstep
            data.ctrl[:7] = q_start + t * (q_goal - q_start)
            data.ctrl[7] = g_start + t * (g_goal - g_start)
            mujoco.mj_step(model, data)
        cube = data.qpos[adr:adr + 3].copy()
        log.append({"label": label, "ik_err_m": round(ik_err, 4),
                    "hand": np.round(data.xpos[model.body('hand').id], 3).tolist(),
                    "cube": np.round(cube, 3).tolist(), "finger_q": np.round(data.qpos[7:9],3).tolist(), "grip_ctrl": float(data.ctrl[7]), "ncon": int(data.ncon)})
        if verbose:
            print(log[-1])

    cx, cy = cube_xy
    move_to([cx, cy, 0.35], 1.5, gripper=255, label="approach")
    move_to([cx, cy, GRASP_HAND_Z], 1.5, label="descend")
    move_to([cx, cy, GRASP_HAND_Z], 0.8, gripper=0, label="close")
    move_to([cx, cy, 0.35], 1.5, label="lift")
    lifted_z = float(data.qpos[adr + 2])
    tx, ty = target_xy
    move_to([tx, ty, 0.35], 1.5, label="carry")
    move_to([tx, ty, GRASP_HAND_Z + 0.01], 1.2, label="lower")
    move_to([tx, ty, GRASP_HAND_Z + 0.01], 0.8, gripper=255, label="open")
    move_to([tx, ty, 0.35], 1.2, label="retreat")
    final = data.qpos[adr:adr + 3].copy()
    dist = float(np.linalg.norm(final[:2] - np.array(target_xy)))
    return {"cube_start": list(cube_xy), "lifted_z": round(lifted_z, 3),
            "final_cube": np.round(final, 3).tolist(),
            "target_dist_m": round(dist, 3),
            "success": bool(lifted_z > 0.15 and dist < 0.07),
            "log": log}


if __name__ == "__main__":
    t0 = time.time()
    trials = [(0.50, 0.00), (0.45, -0.10), (0.55, 0.08), (0.42, 0.12), (0.52, -0.15)]
    results = []
    for xy in trials:
        r = run_trial(xy, verbose=True)
        print("RESULT", {k: r[k] for k in ("cube_start", "lifted_z", "final_cube",
                                           "target_dist_m", "success")})
        results.append(r)
    ok = sum(r["success"] for r in results)
    print(f"\n{ok}/{len(results)} success, wall {time.time()-t0:.1f}s")
    with open("spike_results.json", "w") as f:
        json.dump(results, f, indent=2)
