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
from rl_model import (
    ActorCriticTank,
    DiscreteActorCriticTank,
    SeparateDiscreteActorCriticTank,
    NUM_DISCRETE_MOVES,
    decode_discrete_move,
)
from train_rl import (
    EnvSlot,
    V2_HAS_LOS_INDEX,
    compute_linear_schedule,
    compute_multi_env_gae,
    decode_action_for_godot,
    extract_shoot_mask,
    infer_action_mode_from_checkpoint,
    infer_hidden_dim_from_checkpoint,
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

    def test_discrete_model_log_prob_and_shoot_mask(self):
        model = DiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=64)
        states = torch.zeros(4, FEATURE_DIM_V2)
        states[0, V2_HAS_LOS_INDEX] = 1.0
        states[1, V2_HAS_LOS_INDEX] = 0.0
        states[2, V2_HAS_LOS_INDEX] = 1.0
        states[3, V2_HAS_LOS_INDEX] = 0.0

        mask = extract_shoot_mask(states, obs_version="v2", enabled=True)
        self.assertEqual(mask.tolist(), [1.0, 0.0, 1.0, 0.0])

        actions, log_probs_get, values_get = model.get_action(states, deterministic=False, shoot_mask=mask)
        log_probs_eval, values_eval, entropy = model.evaluate_actions(states, actions, shoot_mask=mask)

        self.assertEqual(actions.shape, (4, 2))
        self.assertEqual(float(actions[1, 1].item()), 0.0)
        self.assertEqual(float(actions[3, 1].item()), 0.0)
        self.assertTrue(torch.allclose(log_probs_get, log_probs_eval, atol=1e-5))
        self.assertTrue(torch.allclose(values_get, values_eval, atol=1e-5))
        self.assertEqual(entropy.shape, (4,))

        for idx in range(NUM_DISCRETE_MOVES):
            mx, my = decode_discrete_move(idx)
            self.assertLessEqual(abs(mx), 1.0)
            self.assertLessEqual(abs(my), 1.0)

        mx, my, shoot = decode_action_for_godot(torch.tensor([[1.0, 1.0]]), "discrete")
        self.assertEqual((mx, my, shoot), (1.0, 0.0, True))

        self.assertEqual(infer_action_mode_from_checkpoint(model.state_dict()), "discrete")
        cont = ActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=64)
        self.assertEqual(infer_action_mode_from_checkpoint(cont.state_dict()), "continuous")

    def test_separate_discrete_model_and_checkpoint_inference(self):
        model = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=256)
        states = torch.randn(6, FEATURE_DIM_V2)
        states[:, V2_HAS_LOS_INDEX] = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        mask = extract_shoot_mask(states, obs_version="v2", enabled=True)

        actions, lp_get, v_get = model.get_action(states, deterministic=False, shoot_mask=mask)
        lp_eval, v_eval, ent = model.evaluate_actions(states, actions, shoot_mask=mask)

        self.assertEqual(actions.shape, (6, 2))
        self.assertEqual(float(actions[1, 1].item()), 0.0)
        self.assertEqual(float(actions[3, 1].item()), 0.0)
        self.assertTrue(torch.allclose(lp_get, lp_eval, atol=1e-5))
        self.assertTrue(torch.allclose(v_get, v_eval, atol=1e-5))
        self.assertEqual(ent.shape, (6,))

        sd = model.state_dict()
        self.assertEqual(infer_action_mode_from_checkpoint(sd), "discrete_sep")
        self.assertEqual(infer_obs_version_from_checkpoint(sd), "v2")
        self.assertEqual(infer_hidden_dim_from_checkpoint(sd, "discrete_sep"), 256)

    def test_multi_env_gae_packs_independently(self):
        model = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=64)
        device = torch.device("cpu")
        s0 = EnvSlot(env_id=0, conn=None, addr=("127.0.0.1", 1))
        s1 = EnvSlot(env_id=1, conn=None, addr=("127.0.0.1", 2))

        for slot, n_steps in ((s0, 3), (s1, 2)):
            slot.last_state_dict = {"radar": {"flat_features_v2": [0.5] * FEATURE_DIM_V2}}
            for _ in range(n_steps):
                slot.states.append(torch.zeros(FEATURE_DIM_V2))
                slot.actions.append(torch.tensor([1.0, 0.0]))
                slot.rewards.append(1.0)
                slot.log_probs.append(torch.tensor(-0.5))
                slot.values.append(torch.tensor(0.2))
                slot.dones.append(False)

        packed = compute_multi_env_gae([s0, s1], model, device, "v2", gamma=0.99, gae_lambda=0.95)
        self.assertIsNotNone(packed)
        b_states, b_actions, b_old_lp, b_returns, b_advs = packed
        self.assertEqual(b_states.shape, (5, FEATURE_DIM_V2))
        self.assertEqual(b_actions.shape, (5, 2))
        self.assertEqual(b_old_lp.shape, (5,))
        self.assertEqual(b_returns.shape, (5,))
        self.assertEqual(b_advs.shape, (5,))


if __name__ == "__main__":
    unittest.main()
