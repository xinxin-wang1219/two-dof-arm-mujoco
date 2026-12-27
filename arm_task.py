#!/usr/bin/env python3
"""MuJoCo 2-DOF planar arm: model inspection, joint PD, and Cartesian path tracking.

Run:
    python arm_task.py

The implementation uses only MuJoCo, NumPy, Matplotlib, and the Python standard
library. The XML timestep is 1 ms. Gravity is disabled so the exercise isolates
joint PD control, inverse kinematics, and trajectory tracking.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "two_dof_arm.xml"
OUTPUT_DIR = ROOT / "outputs"

LINK_LENGTHS = np.array([0.40, 0.30], dtype=float)
Q_INITIAL = np.array([0.0, 0.0], dtype=float)
Q_TARGET = np.array([0.5, -0.3], dtype=float)
P_TARGET = np.array([0.3, 0.2], dtype=float)

DT = 0.001
JOINT_TOLERANCE = 0.01
MAX_JOINT_TIME = 5.0

# Explicit torque PD gains for Question 2.
TORQUE_KP = np.array([12.0, 6.0], dtype=float)
TORQUE_KD = np.array([2.4, 1.2], dtype=float)
TORQUE_LIMIT = np.array([25.0, 15.0], dtype=float)

# Joint-space position-servo gains for Question 3. The servo receives desired
# joint angles from numerical IK and produces torque by a PD law.
POSITION_KP = np.array([160.0, 90.0], dtype=float)
POSITION_KD = np.array([12.0, 6.5], dtype=float)
WAYPOINT_POSITION_TOLERANCE = 1.0e-4
WAYPOINT_VELOCITY_TOLERANCE = 1.0e-3
MAX_STEPS_PER_WAYPOINT = 500

N_PATH_POINTS = 160
IK_POSITION_TOLERANCE = 1.0e-6
IK_MAX_ITERATIONS = 100
IK_DAMPING = 0.02
IK_MAX_STEP = 0.15


@dataclass(frozen=True)
class JointDescription:
    index: int
    name: str
    qpos_address: int
    dof_address: int
    lower_limit: float
    upper_limit: float


@dataclass
class PDResult:
    reached: bool
    timed_out: bool
    elapsed_s: float
    final_q: np.ndarray
    final_qd: np.ndarray
    joint_error_rad: np.ndarray
    error_norm_rad: float
    end_effector_m: np.ndarray
    steps: int


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    position_error_m: float
    iterations: int


@dataclass
class PathIKResult:
    q_desired: np.ndarray
    errors_m: np.ndarray
    iterations: np.ndarray
    warnings: List[str]


@dataclass
class PathExecutionResult:
    actual_trajectory: np.ndarray
    elapsed_s: float
    max_deviation_m: float
    max_waypoint_error_rad: float
    max_steps_for_waypoint: int
    any_waypoint_timeout: bool
    final_q: np.ndarray
    final_qd: np.ndarray
    final_end_effector_m: np.ndarray


def forward_kinematics_analytic(q: Sequence[float], lengths: Sequence[float] = LINK_LENGTHS) -> np.ndarray:
    """Planar 2R forward kinematics using absolute angle q[0] and relative q[1]."""
    q1, q2 = float(q[0]), float(q[1])
    l1, l2 = float(lengths[0]), float(lengths[1])
    return np.array(
        [
            l1 * math.cos(q1) + l2 * math.cos(q1 + q2),
            l1 * math.sin(q1) + l2 * math.sin(q1 + q2),
        ],
        dtype=float,
    )


def jacobian_analytic(q: Sequence[float], lengths: Sequence[float] = LINK_LENGTHS) -> np.ndarray:
    """2x2 planar translational Jacobian d(x, y)/d(q1, q2)."""
    q1, q2 = float(q[0]), float(q[1])
    l1, l2 = float(lengths[0]), float(lengths[1])
    s1, c1 = math.sin(q1), math.cos(q1)
    s12, c12 = math.sin(q1 + q2), math.cos(q1 + q2)
    return np.array(
        [
            [-l1 * s1 - l2 * s12, -l2 * s12],
            [l1 * c1 + l2 * c12, l2 * c12],
        ],
        dtype=float,
    )


class ArmSimulation:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = DT

        self.joint_ids = list(range(self.model.njnt))
        if len(self.joint_ids) != 2:
            raise RuntimeError(f"Expected 2 joints, found {len(self.joint_ids)}")

        self.joints: List[JointDescription] = []
        for joint_id in self.joint_ids:
            joint = self.model.joint(joint_id)
            low, high = self.model.jnt_range[joint_id]
            self.joints.append(
                JointDescription(
                    index=joint_id,
                    name=joint.name,
                    qpos_address=int(self.model.jnt_qposadr[joint_id]),
                    dof_address=int(self.model.jnt_dofadr[joint_id]),
                    lower_limit=float(low),
                    upper_limit=float(high),
                )
            )

        self.qpos_indices = np.array([j.qpos_address for j in self.joints], dtype=int)
        self.dof_indices = np.array([j.dof_address for j in self.joints], dtype=int)
        self.lower_limits = np.array([j.lower_limit for j in self.joints], dtype=float)
        self.upper_limits = np.array([j.upper_limit for j in self.joints], dtype=float)

        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector"
        )
        if self.ee_site_id < 0:
            raise RuntimeError("Site 'end_effector' was not found in the model")

        # Check that the actuator count matches the two controlled joints.
        if self.model.nu != 2:
            raise RuntimeError(f"Expected 2 actuators, found {self.model.nu}")

    def reset(self, q_initial: np.ndarray = Q_INITIAL) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_indices] = np.asarray(q_initial, dtype=float)
        self.data.qvel[self.dof_indices] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.qpos_indices].copy()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.dof_indices].copy()

    def end_effector_position(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id][:2].copy()

    def torque_from_pd(
        self,
        q_desired: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        limit: np.ndarray,
    ) -> np.ndarray:
        q_error = np.asarray(q_desired, dtype=float) - self.joint_positions()
        qd = self.joint_velocities()
        tau = kp * q_error - kd * qd
        return np.clip(tau, -limit, limit)

    def step_with_torque_pd(
        self,
        q_desired: np.ndarray,
        kp: np.ndarray = TORQUE_KP,
        kd: np.ndarray = TORQUE_KD,
        limit: np.ndarray = TORQUE_LIMIT,
    ) -> None:
        tau = self.torque_from_pd(q_desired, kp, kd, limit)
        self.data.ctrl[:] = tau
        mujoco.mj_step(self.model, self.data)


class NumericalIK:
    """Damped least-squares IK using MuJoCo's site Jacobian."""

    def __init__(self, simulation: ArmSimulation):
        self.model = simulation.model
        self.data = mujoco.MjData(self.model)
        self.qpos_indices = simulation.qpos_indices.copy()
        self.dof_indices = simulation.dof_indices.copy()
        self.lower_limits = simulation.lower_limits.copy()
        self.upper_limits = simulation.upper_limits.copy()
        self.site_id = simulation.ee_site_id

    def _position_and_jacobian(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[self.qpos_indices] = q
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        position = self.data.site_xpos[self.site_id][:2].copy()
        jacp = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacSite(self.model, self.data, jacp, None, self.site_id)
        jacobian = jacp[:2, self.dof_indices]
        return position, jacobian

    def solve(
        self,
        p_target: np.ndarray,
        q_seed: np.ndarray,
        damping: float = IK_DAMPING,
        max_iterations: int = IK_MAX_ITERATIONS,
        position_tolerance: float = IK_POSITION_TOLERANCE,
        max_step: float = IK_MAX_STEP,
    ) -> IKResult:
        target = np.asarray(p_target, dtype=float)
        q = np.clip(np.asarray(q_seed, dtype=float).copy(), self.lower_limits, self.upper_limits)

        for iteration in range(max_iterations + 1):
            position, jacobian = self._position_and_jacobian(q)
            error = target - position
            error_norm = float(np.linalg.norm(error))
            if error_norm <= position_tolerance:
                return IKResult(True, q.copy(), error_norm, iteration)

            if iteration == max_iterations:
                break

            # dq = J^T (J J^T + lambda^2 I)^(-1) e
            normal_matrix = jacobian @ jacobian.T + (damping**2) * np.eye(2)
            dq = jacobian.T @ np.linalg.solve(normal_matrix, error)

            dq_norm = float(np.linalg.norm(dq))
            if dq_norm > max_step:
                dq *= max_step / dq_norm
            if dq_norm < 1.0e-12:
                break

            q = np.clip(q + dq, self.lower_limits, self.upper_limits)

        final_position, _ = self._position_and_jacobian(q)
        final_error = float(np.linalg.norm(target - final_position))
        return IKResult(final_error <= position_tolerance, q.copy(), final_error, max_iterations)


def run_joint_pd_control(
    simulation: ArmSimulation,
    q_target: np.ndarray = Q_TARGET,
    tolerance: float = JOINT_TOLERANCE,
    max_time: float = MAX_JOINT_TIME,
) -> PDResult:
    max_steps = int(round(max_time / simulation.model.opt.timestep))
    reached = False
    steps = 0

    for step in range(1, max_steps + 1):
        simulation.step_with_torque_pd(q_target)
        steps = step
        error = np.asarray(q_target, dtype=float) - simulation.joint_positions()
        if float(np.linalg.norm(error)) < tolerance:
            reached = True
            break

    error = np.asarray(q_target, dtype=float) - simulation.joint_positions()
    error_norm = float(np.linalg.norm(error))
    return PDResult(
        reached=reached,
        timed_out=(not reached and steps >= max_steps),
        elapsed_s=float(simulation.data.time),
        final_q=simulation.joint_positions(),
        final_qd=simulation.joint_velocities(),
        joint_error_rad=error,
        error_norm_rad=error_norm,
        end_effector_m=simulation.end_effector_position(),
        steps=steps,
    )


def solve_linear_path_ik(
    solver: NumericalIK,
    waypoints: np.ndarray,
    q_start: np.ndarray,
) -> PathIKResult:
    last_feasible = np.asarray(q_start, dtype=float).copy()
    q_desired: List[np.ndarray] = []
    errors: List[float] = []
    iterations: List[int] = []
    warnings: List[str] = []

    for index, point in enumerate(waypoints):
        result = solver.solve(point, last_feasible)
        if result.success:
            last_feasible = result.q.copy()
            q_desired.append(result.q.copy())
            errors.append(result.position_error_m)
            iterations.append(result.iterations)
        else:
            warning = (
                f"IK warning: path point {index} at {point.tolist()} is unreachable "
                f"(best error {result.position_error_m:.6g} m); keeping previous feasible q="
                f"{last_feasible.tolist()}"
            )
            warnings.append(warning)
            print(f"[WARNING] {warning}")
            q_desired.append(last_feasible.copy())
            errors.append(result.position_error_m)
            iterations.append(result.iterations)

    return PathIKResult(
        q_desired=np.vstack(q_desired),
        errors_m=np.asarray(errors, dtype=float),
        iterations=np.asarray(iterations, dtype=int),
        warnings=warnings,
    )


def distance_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Euclidean distance from each 2D point to the finite line segment start-end."""
    points = np.asarray(points, dtype=float)
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    segment = end - start
    denominator = float(np.dot(segment, segment))
    if denominator <= 0.0:
        return np.linalg.norm(points - start, axis=1)
    scale = ((points - start) @ segment) / denominator
    scale = np.clip(scale, 0.0, 1.0)
    closest = start + scale[:, None] * segment
    return np.linalg.norm(points - closest, axis=1)


def execute_path_with_position_servo(
    simulation: ArmSimulation,
    q_desired: np.ndarray,
    p_ideal_start: np.ndarray,
    p_ideal_end: np.ndarray,
) -> PathExecutionResult:
    records: List[Tuple[float, int, float, float, float, float]] = []
    max_waypoint_error = 0.0
    max_steps_used = 0
    any_timeout = False

    # Record the initial state as the first actual-trajectory sample.
    ee = simulation.end_effector_position()
    q_now = simulation.joint_positions()
    records.append(
        (
            float(simulation.data.time),
            0,
            q_now[0],
            q_now[1],
            ee[0],
            ee[1],
        )
    )

    for waypoint_index, q_command in enumerate(q_desired):
        reached = False
        used_steps = 0
        for step_in_waypoint in range(1, MAX_STEPS_PER_WAYPOINT + 1):
            simulation.step_with_torque_pd(
                q_command, POSITION_KP, POSITION_KD, TORQUE_LIMIT
            )
            used_steps = step_in_waypoint
            q_now = simulation.joint_positions()
            qd_now = simulation.joint_velocities()
            error_norm = float(np.linalg.norm(q_command - q_now))
            max_waypoint_error = max(max_waypoint_error, error_norm)
            ee = simulation.end_effector_position()
            records.append(
                (
                    float(simulation.data.time),
                    waypoint_index,
                    q_now[0],
                    q_now[1],
                    ee[0],
                    ee[1],
                )
            )
            if (
                error_norm <= WAYPOINT_POSITION_TOLERANCE
                and float(np.linalg.norm(qd_now)) <= WAYPOINT_VELOCITY_TOLERANCE
            ):
                reached = True
                break

        max_steps_used = max(max_steps_used, used_steps)
        if not reached:
            any_timeout = True
            print(
                f"[POSITION WARNING] waypoint {waypoint_index} was not settled within "
                f"{MAX_STEPS_PER_WAYPOINT} simulation steps"
            )

    trajectory = np.asarray(records, dtype=float)
    deviations = distance_to_segment(trajectory[:, 4:6], p_ideal_start, p_ideal_end)
    max_deviation = float(np.max(deviations))

    return PathExecutionResult(
        actual_trajectory=np.column_stack([trajectory, deviations]),
        elapsed_s=float(simulation.data.time),
        max_deviation_m=max_deviation,
        max_waypoint_error_rad=max_waypoint_error,
        max_steps_for_waypoint=max_steps_used,
        any_waypoint_timeout=any_timeout,
        final_q=simulation.joint_positions(),
        final_qd=simulation.joint_velocities(),
        final_end_effector_m=simulation.end_effector_position(),
    )


def save_csv(path: Path, header: Sequence[str], rows: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow([f"{float(value):.10g}" for value in row])


def save_plot(
    path: Path,
    ideal_waypoints: np.ndarray,
    actual_trajectory: np.ndarray,
    p_start: np.ndarray,
    p_target: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    actual_xy = actual_trajectory[:, 4:6]
    waypoint_actual_xy = []
    for waypoint_index in range(len(ideal_waypoints)):
        mask = actual_trajectory[:, 1].astype(int) == waypoint_index
        if np.any(mask):
            waypoint_actual_xy.append(actual_xy[np.where(mask)[0][-1]])
    waypoint_actual = np.asarray(waypoint_actual_xy)

    fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=150)
    ax.plot(ideal_waypoints[:, 0], ideal_waypoints[:, 1], "--", lw=2.0, label="Ideal straight path")
    ax.plot(actual_xy[:, 0], actual_xy[:, 1], lw=1.5, label="Actual end-effector path")
    if len(waypoint_actual):
        ax.scatter(
            waypoint_actual[:, 0],
            waypoint_actual[:, 1],
            s=10,
            label="Actual state at each IK waypoint",
        )
    ax.scatter([p_start[0]], [p_start[1]], s=55, marker="o", label="Start")
    ax.scatter([p_target[0]], [p_target[1]], s=65, marker="*", label="Target")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Cartesian straight-line tracking with numerical IK")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_assignment(verbose: bool = True) -> Dict[str, object]:
    lines: List[str] = []

    def emit(message: str = "") -> None:
        lines.append(message)
        if verbose:
            print(message)

    simulation = ArmSimulation(MODEL_PATH)
    timestep = float(simulation.model.opt.timestep)
    if not math.isclose(timestep, DT, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"Model timestep is {timestep}, expected {DT}")

    emit("=" * 72)
    emit("一、模型信息")
    emit("=" * 72)
    emit(f"仿真引擎: MuJoCo {mujoco.__version__}")
    emit(f"关节数量: {simulation.model.njnt}")
    for number, joint in enumerate(simulation.joints, start=1):
        emit(
            f"关节 {number}: 名称={joint.name}, "
            f"限位=[{joint.lower_limit:.6f}, {joint.upper_limit:.6f}] rad, "
            f"qpos地址={joint.qpos_address}, dof地址={joint.dof_address}"
        )
    emit(f"仿真步长: {timestep:.3f} s")
    emit(f"连杆长度: L1={LINK_LENGTHS[0]:.2f} m, L2={LINK_LENGTHS[1]:.2f} m")

    emit("")
    emit("=" * 72)
    emit("二、关节空间 PD 控制")
    emit("=" * 72)
    simulation.reset(Q_INITIAL)
    emit(f"初始关节角 q_initial: {np.array2string(Q_INITIAL, precision=6)} rad")
    emit(f"目标关节角 q_target:  {np.array2string(Q_TARGET, precision=6)} rad")
    emit(f"Kp: {TORQUE_KP.tolist()} N*m/rad, Kd: {TORQUE_KD.tolist()} N*m*s/rad")
    emit(f"力矩限幅: +/-{TORQUE_LIMIT.tolist()} N*m")
    emit(
        f"终止条件: 关节误差范数 < {JOINT_TOLERANCE:.3f} rad 或仿真时间 > {MAX_JOINT_TIME:.1f} s"
    )
    pd_result = run_joint_pd_control(simulation)
    emit(f"是否收敛: {pd_result.reached}")
    emit(f"是否超时: {pd_result.timed_out}")
    emit(f"仿真用时: {pd_result.elapsed_s:.3f} s ({pd_result.steps} 步)")
    emit(f"最终关节角: {np.array2string(pd_result.final_q, precision=9)} rad")
    emit(f"最终关节速度: {np.array2string(pd_result.final_qd, precision=6)} rad/s")
    emit(f"关节误差: {np.array2string(pd_result.joint_error_rad, precision=9)} rad")
    emit(f"关节误差二范数: {pd_result.error_norm_rad:.9f} rad")
    emit(
        f"PD 结束时的末端坐标: [{pd_result.end_effector_m[0]:.9f}, "
        f"{pd_result.end_effector_m[1]:.9f}] m"
    )
    if not pd_result.reached:
        raise RuntimeError("Joint PD control did not converge within 5 seconds")

    emit("")
    emit("=" * 72)
    emit("三、直线轨迹数值逆运动学与位置控制")
    emit("=" * 72)
    p_start = pd_result.end_effector_m.copy()
    ideal_waypoints = np.column_stack(
        [
            np.linspace(p_start[0], P_TARGET[0], N_PATH_POINTS),
            np.linspace(p_start[1], P_TARGET[1], N_PATH_POINTS),
        ]
    )
    emit(f"轨迹起点: [{p_start[0]:.9f}, {p_start[1]:.9f}] m")
    emit(f"目标末端坐标 p_target: [{P_TARGET[0]:.6f}, {P_TARGET[1]:.6f}] m")
    emit(f"直线离散路径点数: {N_PATH_POINTS}")
    emit(
        f"IK方法: 阻尼最小二乘, damping={IK_DAMPING}, "
        f"位置容差={IK_POSITION_TOLERANCE:.1e} m, 最大迭代={IK_MAX_ITERATIONS}"
    )

    ik_solver = NumericalIK(simulation)
    # Defensive path: demonstrate the required unreachable behavior without
    # changing the feasible sequence used by the assignment.
    unreachable_probe = solve_linear_path_ik(
        ik_solver, np.array([[1.0, 0.0]]), pd_result.final_q
    )
    if (
        len(unreachable_probe.warnings) == 1
        and np.allclose(unreachable_probe.q_desired[0], pd_result.final_q)
    ):
        emit(
            "[可达性自检] 目标 [1.0, 0.0] m 不可达；求解器返回失败，"
            "轨迹生成器已输出 WARNING 并保持上一可行关节角。"
        )

    path_ik = solve_linear_path_ik(ik_solver, ideal_waypoints, pd_result.final_q)
    emit(f"路径中点最大 IK 残差: {np.max(path_ik.errors_m):.3e} m")
    emit(f"路径 IK 警告数量: {len(path_ik.warnings)}")
    emit(
        f"位置控制: 关节空间 PD 位置伺服, Kp={POSITION_KP.tolist()}, "
        f"Kd={POSITION_KD.tolist()}"
    )
    emit(
        f"每个路径点等待条件: 关节跟随误差 <= {WAYPOINT_POSITION_TOLERANCE:.1e} rad "
        f"且速度范数 <= {WAYPOINT_VELOCITY_TOLERANCE:.1e} rad/s，"
        f"最多 {MAX_STEPS_PER_WAYPOINT} 步"
    )

    path_result = execute_path_with_position_servo(
        simulation, path_ik.q_desired, p_start, P_TARGET
    )
    actual_trajectory = path_result.actual_trajectory
    emit(f"实际轨迹记录点数: {len(actual_trajectory)}")
    emit(f"轨迹执行完成时的仿真时间: {path_result.elapsed_s:.3f} s")
    emit(f"单个路径点最多等待步数: {path_result.max_steps_for_waypoint}")
    emit(f"路径点执行是否出现超时: {path_result.any_waypoint_timeout}")
    emit(f"执行期间最大路径点跟踪误差: {path_result.max_waypoint_error_rad:.9f} rad")
    emit(f"最终关节角: {np.array2string(path_result.final_q, precision=9)} rad")
    emit(f"最终末端笛卡尔坐标: [{path_result.final_end_effector_m[0]:.9f}, "
         f"{path_result.final_end_effector_m[1]:.9f}] m")
    emit(f"实际末端轨迹到理想直线的最大偏差: {path_result.max_deviation_m:.9f} m")
    emit(
        f"等价表示: {path_result.max_deviation_m * 1000.0:.6f} mm "
        f"({path_result.max_deviation_m * 1.0e6:.3f} um)"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_csv(
        OUTPUT_DIR / "ik_waypoints.csv",
        ["index", "target_x_m", "target_y_m", "q1_desired_rad", "q2_desired_rad", "ik_error_m", "iterations"],
        np.column_stack(
            [
                np.arange(N_PATH_POINTS, dtype=float),
                ideal_waypoints,
                path_ik.q_desired,
                path_ik.errors_m,
                path_ik.iterations.astype(float),
            ]
        ),
    )
    save_csv(
        OUTPUT_DIR / "actual_trajectory.csv",
        ["sim_time_s", "waypoint_index", "q1_rad", "q2_rad", "x_actual_m", "y_actual_m", "deviation_to_line_m"],
        actual_trajectory,
    )
    save_plot(
        OUTPUT_DIR / "trajectory.png",
        ideal_waypoints,
        actual_trajectory,
        p_start,
        P_TARGET,
    )
    (OUTPUT_DIR / "run_output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Simple FK/Jacobian sanity check against MuJoCo's site and analytical model.
    fk_error = float(
        np.linalg.norm(
            forward_kinematics_analytic(path_result.final_q)
            - path_result.final_end_effector_m
        )
    )

    return {
        "simulation": simulation,
        "pd": pd_result,
        "path_ik": path_ik,
        "path_execution": path_result,
        "ideal_waypoints": ideal_waypoints,
        "fk_consistency_error_m": fk_error,
    }


def main() -> None:
    result = run_assignment(verbose=True)
    print(f"模型 FK 与 MuJoCo 位姿一致性检查误差: {result['fk_consistency_error_m']:.3e} m")
    print(f"输出文件目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
