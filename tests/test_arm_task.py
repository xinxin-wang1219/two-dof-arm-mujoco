import unittest

import numpy as np

from arm_task import (
    ArmSimulation,
    NumericalIK,
    distance_to_segment,
    forward_kinematics_analytic,
    jacobian_analytic,
    run_joint_pd_control,
    run_assignment,
    solve_linear_path_ik,
)


class ArmTaskTests(unittest.TestCase):
    def setUp(self):
        self.sim = ArmSimulation()

    def test_model_has_two_limited_joints(self):
        self.assertEqual(self.sim.model.njnt, 2)
        self.assertEqual(
            [joint.name for joint in self.sim.joints],
            ["shoulder_joint", "elbow_joint"],
        )
        np.testing.assert_allclose(self.sim.lower_limits, [-np.pi, -np.pi], atol=1e-12)
        np.testing.assert_allclose(self.sim.upper_limits, [np.pi, np.pi], atol=1e-12)
        self.assertAlmostEqual(float(self.sim.model.opt.timestep), 0.001, places=12)

    def test_analytic_forward_kinematics_matches_mujoco(self):
        q = np.array([0.5, -0.3])
        self.sim.reset(q)
        np.testing.assert_allclose(
            forward_kinematics_analytic(q),
            self.sim.end_effector_position(),
            atol=1e-10,
        )

    def test_analytic_jacobian_matches_finite_difference(self):
        q = np.array([0.42, -0.27])
        analytic = jacobian_analytic(q)
        epsilon = 1e-7
        numerical = np.zeros((2, 2))
        for column in range(2):
            dq = np.zeros(2)
            dq[column] = epsilon
            numerical[:, column] = (
                forward_kinematics_analytic(q + dq)
                - forward_kinematics_analytic(q - dq)
            ) / (2.0 * epsilon)
        np.testing.assert_allclose(analytic, numerical, atol=1e-7)

    def test_joint_pd_reaches_target_within_five_seconds(self):
        self.sim.reset([0.0, 0.0])
        result = run_joint_pd_control(self.sim)
        self.assertTrue(result.reached)
        self.assertFalse(result.timed_out)
        self.assertLess(result.elapsed_s, 5.0)
        self.assertLess(result.error_norm_rad, 0.01)
        self.assertEqual(self.sim.model.opt.timestep, 0.001)

    def test_dls_ik_reaches_planar_target(self):
        solver = NumericalIK(self.sim)
        result = solver.solve(np.array([0.3, 0.2]), np.array([0.5, -0.3]))
        self.assertTrue(result.success)
        self.assertLessEqual(result.position_error_m, 1e-6)
        self.assertLessEqual(result.q[0], np.pi)
        self.assertGreaterEqual(result.q[0], -np.pi)

    def test_unreachable_ik_keeps_last_feasible_angles(self):
        solver = NumericalIK(self.sim)
        q_seed = np.array([0.4, -0.2])
        result = solve_linear_path_ik(solver, np.array([[1.0, 0.0]]), q_seed)
        self.assertEqual(len(result.warnings), 1)
        np.testing.assert_allclose(result.q_desired[0], q_seed)

    def test_distance_to_segment(self):
        points = np.array([[0.5, 0.1], [0.5, -0.2], [2.0, 0.0]])
        distances = distance_to_segment(points, np.array([0.0, 0.0]), np.array([1.0, 0.0]))
        np.testing.assert_allclose(distances, [0.1, 0.2, 1.0])

    def test_full_cartesian_path_has_no_timeouts_and_sub_millimeter_deviation(self):
        result = run_assignment(verbose=False)
        execution = result["path_execution"]
        self.assertFalse(execution.any_waypoint_timeout)
        self.assertEqual(len(result["path_ik"].warnings), 0)
        self.assertEqual(len(result["ideal_waypoints"]), 160)
        self.assertLess(execution.max_deviation_m, 0.001)
        self.assertLess(
            float(np.linalg.norm(execution.final_end_effector_m - np.array([0.3, 0.2]))),
            3.0e-4,
        )


if __name__ == "__main__":
    unittest.main()
