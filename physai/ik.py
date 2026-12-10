"""Numerical inverse kinematics with damped least squares (explained in week1/day3)."""
import mujoco
import numpy as np


def solve_ik(model, data, site, target, joints, iters=200, damping=1e-3, tol=1e-4, step=0.5):
    """Find joint angles that move `site` to the 3D point `target`.

    joints: names of the joints IK may change (others stay where they are).
    Returns the joint angles (array, same order as `joints`). Does not change `data`.
    """
    d = mujoco.MjData(model)
    d.qpos[:] = data.qpos
    site_id = model.site(site).id
    qadr = [model.joint(j).qposadr[0] for j in joints]
    dadr = [model.joint(j).dofadr[0] for j in joints]
    jacp = np.zeros((3, model.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)   # the Jacobian needs this too
        err = np.asarray(target) - d.site_xpos[site_id]
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(model, d, jacp, None, site_id)
        J = jacp[:, dadr]
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
        for a, j, v in zip(qadr, joints, step * dq):
            lo, hi = model.joint(j).range
            d.qpos[a] = np.clip(d.qpos[a] + v, lo, hi) if lo < hi else d.qpos[a] + v
    return np.array([d.qpos[a] for a in qadr])
