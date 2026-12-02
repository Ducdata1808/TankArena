import os
import sys
import unittest
import numpy as np
import torch

AI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from dataset import (
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    extract_features,
    get_feature_dim,
)
from rl_model import ActorCriticTank
from train_rl import (
    compute_linear_schedule,
    infer_obs_version_from_checkpoint,
    next_curriculum_stage,
)


class ObservationExtractionTests(unittest.TestCase):
    def test_feature_dim_lookup(self):
        self.assertEqual(get_feature_dim("v1"), 23)
        self.assertEqual(get_feature_dim("v2"), 30)
        with self.assertRaises(ValueError):
            get_feature_dim("v99")

    def test_v1_extraction_shape(self):
        state = {
            "health": 2,
            "max_health": 3,
            "ammo": 4,
            "max_ammo": 5,
            "ammo_cooldown": 1.0,
            "radar": {"flat_features": [0.5] * 20},
        }
        vec = extract_features(state, obs_version="v1")
        self.assertEqual(vec.shape, (FEATURE_DIM_V1,))
        self.assertEqual(vec.dtype, np.float32)

    def test_v2_extraction_direct_and_fallback(self):
        direct_state = {"radar": {"flat_features_v2": [0.25] * 30}}
        vec_direct = extract_features(direct_state, obs_version="v2")
        self.assertEqual(vec_direct.shape, (FEATURE_DIM_V2,))
        self.assertAlmostEqual(float(vec_direct[0]), 0.25, places=5)

        fallback_state = {
            "position": [640.0, 360.0],
            "rotation": 0.0,
            "health": 3,
            "max_health": 3,
            "ammo": 5,
            "max_ammo": 5,
            "radar": {
                "nearest_enemy": {
                    "found": True,
                    "distance_normalized": 0.3,
                    "relative_angle_rad": 0.0,
                    "has_los": True,
                },
                "nearest_bullet": {"found": False},
            },
        }
        vec_fb = extract_features(fallback_state, obs_version="v2")
        self.assertEqual(vec_fb.shape, (FEATURE_DIM_V2,))
        self.assertAlmostEqual(float(vec_fb[25]), 1.0, places=5)  # has_los


class ActorCriticAndPPOTests(unittest.TestCase):
    def test_v1_and_v2_log_prob_consistency(self):
        for dim in (FEATURE_DIM_V1, FEATURE_DIM_V2):
            model = ActorCriticTank(state_dim=dim, hidden_dim=64)
            state = torch.randn(4, dim)
            actions, log_probs_get, values_get = model.get_action(state, deterministic=False)
            log_probs_eval, values_eval, entropy = model.evaluate_actions(state, actions)

            self.assertEqual(actions.shape, (4, 3))
            self.assertTrue(torch.allclose(log_probs_get, log_probs_eval, atol=1e-5))
            self.assertTrue(torch.allclose(values_get, values_eval, atol=1e-5))
            self.assertEqual(entropy.shape, (4,))

    def test_log_std_is_clamped(self):
        model = ActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=64)
        with torch.no_grad():
            model.actor_move_log_std.fill_(10.0)
        _, move_std_hi, _, _ = model(torch.zeros(1, FEATURE_DIM_V2))
        self.assertLessEqual(float(move_std_hi.max().item()), float(np.exp(model.LOG_STD_MAX)) + 1e-5)

        with torch.no_grad():
            model.actor_move_log_std.fill_(-10.0)
        _, move_std_lo, _, _ = model(torch.zeros(1, FEATURE_DIM_V2))
        self.assertGreaterEqual(float(move_std_lo.min().item()), float(np.exp(model.LOG_STD_MIN)) - 1e-5)

    def test_infer_obs_version_from_checkpoint(self):
        m1 = ActorCriticTank(state_dim=FEATURE_DIM_V1, hidden_dim=64)
        m2 = ActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=64)
        self.assertEqual(infer_obs_version_from_checkpoint(m1.state_dict()), "v1")
        self.assertEqual(infer_obs_version_from_checkpoint({"model_state_dict": m2.state_dict()}), "v2")

    def test_linear_schedule_and_curriculum(self):
        self.assertAlmostEqual(compute_linear_schedule(0, 10, 1.0, 0.1), 1.0)
        self.assertAlmostEqual(compute_linear_schedule(9, 10, 1.0, 0.1), 0.1)
        self.assertEqual(next_curriculum_stage(0, 13.0, 20, 10), 1)
        self.assertEqual(next_curriculum_stage(0, 13.0, 5, 10), 0)
        self.assertEqual(next_curriculum_stage(1, 16.0, 20, 12), 2)
        self.assertEqual(next_curriculum_stage(2, 19.0, 20, 10), 3)


if __name__ == "__main__":
    unittest.main()
