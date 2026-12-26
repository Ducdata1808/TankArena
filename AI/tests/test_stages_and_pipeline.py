import json
import os
import random
import sys
import tempfile
import unittest
import numpy as np
import torch

AI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from dataset import (
    FEATURE_DIM_V2,
    FEATURE_DIM_V3,
    FrameStacker,
    get_feature_dim,
)
from rl_model import (
    DiscreteActorCriticTank,
    SeparateDiscreteActorCriticTank,
    expand_v2_state_dict_to_v3,
)
from train_rl import (
    EnvSlot,
    OpponentPoolManager,
    TrainingHeatmapTracker,
    V2_HAS_LOS_INDEX,
    compute_multi_env_gae,
    extract_shoot_mask,
    infer_frame_stack_from_checkpoint,
    infer_obs_version_from_checkpoint,
    infer_round_outcome,
    next_curriculum_stage,
    parse_args as parse_train_args,
    parse_curriculum_thresholds,
    resolve_training_scenes,
    should_save_pool_snapshot,
)
from eval_rl import run_behavioral_probe
from play_vs_rl import load_trained_rl_model, resolve_difficulty_settings
from run_training_pipeline import (
    build_stage_commands,
    load_pipeline_state,
    package_difficulties,
    parse_args as parse_pipeline_args,
    save_pipeline_state,
)


class Stage1To3Tests(unittest.TestCase):
    def test_v3_frame_stacker_and_shoot_mask(self):
        self.assertEqual(get_feature_dim("v3"), FEATURE_DIM_V3)
        self.assertEqual(get_feature_dim("v3", frame_stack=4), FEATURE_DIM_V2 * 4)

        stacker = FrameStacker(frame_stack=3, base_dim=FEATURE_DIM_V2)
        f1 = np.full(FEATURE_DIM_V2, 0.1, dtype=np.float32)
        f2 = np.full(FEATURE_DIM_V2, 0.2, dtype=np.float32)
        f3 = np.full(FEATURE_DIM_V2, 0.3, dtype=np.float32)
        f3[V2_HAS_LOS_INDEX] = 1.0

        s1 = stacker.push(f1)
        self.assertEqual(s1.shape, (FEATURE_DIM_V3,))
        self.assertTrue(np.allclose(s1[:30], f1))
        self.assertTrue(np.allclose(s1[60:], f1))

        s2 = stacker.push(f2)
        self.assertTrue(np.allclose(s2[:30], f1))
        self.assertTrue(np.allclose(s2[30:60], f1))
        self.assertTrue(np.allclose(s2[60:], f2))

        peeked = stacker.peek(f3)
        self.assertTrue(np.allclose(peeked[60:], f3))
        # peek không làm thay đổi trạng thái nội bộ
        self.assertTrue(np.allclose(stacker.peek()[60:], f2))

        s3 = stacker.push(f3)
        batch = torch.from_numpy(np.stack([s1, s3], axis=0))
        mask = extract_shoot_mask(batch, obs_version="v3", enabled=True)
        self.assertEqual(mask.tolist(), [0.0, 1.0])

        stacker.reset()
        self.assertTrue(np.allclose(stacker.peek(), np.zeros(FEATURE_DIM_V3, dtype=np.float32)))

    def test_v2_to_v3_warm_start_preserves_exact_policy_and_value(self):
        for cls in (SeparateDiscreteActorCriticTank, DiscreteActorCriticTank):
            m_v2 = cls(state_dim=FEATURE_DIM_V2, hidden_dim=64)
            m_v2.eval()
            expanded_sd = expand_v2_state_dict_to_v3(m_v2.state_dict(), frame_stack=3)

            m_v3 = cls(state_dim=FEATURE_DIM_V3, hidden_dim=64)
            m_v3.load_state_dict(expanded_sd)
            m_v3.eval()

            self.assertEqual(infer_obs_version_from_checkpoint(m_v3.state_dict()), "v3")
            self.assertEqual(infer_frame_stack_from_checkpoint(m_v3.state_dict()), 3)

            old_1 = torch.randn(4, FEATURE_DIM_V2)
            old_2 = torch.randn(4, FEATURE_DIM_V2)
            cur = torch.randn(4, FEATURE_DIM_V2)
            stacked = torch.cat([old_1, old_2, cur], dim=-1)

            with torch.no_grad():
                ml2, sl2, v2 = m_v2.forward(cur)
                ml3, sl3, v3 = m_v3.forward(stacked)

            self.assertTrue(torch.allclose(ml2, ml3, atol=1e-5))
            self.assertTrue(torch.allclose(sl2, sl3, atol=1e-5))
            self.assertTrue(torch.allclose(v2, v3, atol=1e-5))

    def test_custom_curriculum_thresholds_and_outcome_inference(self):
        th = parse_curriculum_thresholds("6.0,10.0,14.0")
        self.assertEqual(th, (6.0, 10.0, 14.0))
        self.assertEqual(next_curriculum_stage(0, 6.5, 20, 10, thresholds=th), 1)
        self.assertEqual(next_curriculum_stage(1, 10.5, 20, 10, thresholds=th), 2)
        self.assertEqual(next_curriculum_stage(2, 14.5, 20, 10, thresholds=th), 3)
        # Kiểm tra khóa Win-Rate: đủ điểm nhưng WR thấp -> không được nhảy Stage sớm
        self.assertEqual(next_curriculum_stage(1, 12.0, 30, 12, thresholds=th, win_rate=0.45, min_win_rate=0.60), 1)
        self.assertEqual(next_curriculum_stage(1, 12.0, 30, 12, thresholds=th, win_rate=0.65, min_win_rate=0.60), 2)

        self.assertEqual(infer_round_outcome({"round_result": "win"}, -2.0), "win")
        self.assertEqual(infer_round_outcome({"round_result": "loss"}, 12.0), "loss")
        self.assertEqual(infer_round_outcome({"round_result": "timeout"}, 0.0), "timeout")
        self.assertEqual(infer_round_outcome({"state": {"health": 0}}, -5.0), "loss")
        self.assertEqual(infer_round_outcome({"state": {"health": 2}}, 12.0), "win")

    def test_multi_env_gae_with_v3_frame_stack(self):
        model = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V3, hidden_dim=64)
        slot = EnvSlot(env_id=0, conn=None, addr=("127.0.0.1", 1))
        obs_np = slot.build_obs({"radar": {"flat_features_v2": [0.4] * FEATURE_DIM_V2}}, "v3", frame_stack=3)
        slot.last_obs_np = obs_np
        for _ in range(3):
            slot.states.append(torch.from_numpy(obs_np))
            slot.actions.append(torch.tensor([2.0, 1.0]))
            slot.rewards.append(0.5)
            slot.log_probs.append(torch.tensor(-0.4))
            slot.values.append(torch.tensor(0.1))
            slot.dones.append(False)

        packed = compute_multi_env_gae([slot], model, torch.device("cpu"), "v3", 0.99, 0.95, frame_stack=3)
        self.assertIsNotNone(packed)
        self.assertEqual(packed[0].shape, (3, FEATURE_DIM_V3))

    def test_opponent_pool_manager_heterogeneous_v2_and_v3(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pool_mgr = OpponentPoolManager(tmpdir, device=torch.device("cpu"), max_cache=4)
            m_v2 = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=32)
            m_v3 = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V3, hidden_dim=32)

            p1 = pool_mgr.save_snapshot(
                {"model_state_dict": m_v2.state_dict(), "obs_version": "v2", "action_mode": "discrete_sep", "hidden_dim": 32},
                iteration=50,
            )
            p2 = pool_mgr.save_snapshot(
                {"model_state_dict": m_v2.state_dict(), "obs_version": "v2", "action_mode": "discrete_sep", "hidden_dim": 32},
                iteration=100,
            )
            p3 = pool_mgr.save_snapshot(
                {"model_state_dict": m_v3.state_dict(), "obs_version": "v3", "frame_stack": 3, "action_mode": "discrete_sep", "hidden_dim": 32},
                iteration=150,
            )
            self.assertEqual(len(pool_mgr.list_checkpoints()), 3)

            rng = random.Random(42)
            picks = [pool_mgr.sample_checkpoint_path(recent_prob=0.8, rng=rng) for _ in range(100)]
            self.assertIn(p3, picks)
            self.assertTrue(any(p in (p1, p2) for p in picks))

            e_v2 = pool_mgr.get_model_entry(p1)
            e_v3 = pool_mgr.get_model_entry(p3)
            self.assertEqual((e_v2.obs_version, e_v2.frame_stack), ("v2", 1))
            self.assertEqual((e_v3.obs_version, e_v3.frame_stack), ("v3", 3))

            slot = EnvSlot(env_id=1, conn=None, addr=("127.0.0.1", 2), player_id=1)
            obs2 = slot.build_opponent_obs({"radar": {"flat_features_v2": [0.2] * 30}}, e_v2.obs_version, e_v2.frame_stack)
            obs3 = slot.build_opponent_obs({"radar": {"flat_features_v2": [0.2] * 30}}, e_v3.obs_version, e_v3.frame_stack)
            self.assertEqual(obs2.shape, (FEATURE_DIM_V2,))
            self.assertEqual(obs3.shape, (FEATURE_DIM_V3,))

    def test_opponent_pool_sorts_seed_before_iter_chronologically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pool_mgr = OpponentPoolManager(tmpdir, device=torch.device("cpu"))
            # Tạo 2 bản hạt giống và các bản iter (kể cả mốc 10000 > 9999)
            names = [
                "pool_iter_0810.pt",
                "pool_seed_0300_n1.pt",
                "pool_iter_1110.pt",
                "pool_seed_0000_n0.pt",
                "pool_iter_0560.pt",
                "pool_iter_10000.pt",
            ]
            for name in names:
                with open(os.path.join(tmpdir, name), "wb") as f:
                    f.write(b"stub")

            ordered = [os.path.basename(p) for p in pool_mgr.list_checkpoints()]
            self.assertEqual(
                ordered,
                [
                    "pool_seed_0000_n0.pt",
                    "pool_seed_0300_n1.pt",
                    "pool_iter_0560.pt",
                    "pool_iter_0810.pt",
                    "pool_iter_1110.pt",
                    "pool_iter_10000.pt",
                ],
            )
            # Khi recent_prob=1.0, chỉ chọn trong nhóm iter mới nhất (không bao giờ bốc pool_seed_*)
            rng = random.Random(7)
            for _ in range(30):
                picked = os.path.basename(pool_mgr.sample_checkpoint_path(recent_prob=1.0, rng=rng))
                self.assertIn(picked, ("pool_iter_1110.pt", "pool_iter_10000.pt"))

    def test_training_heatmap_tracker_records_and_exports(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = TrainingHeatmapTracker(out_dir=tmpdir, max_positions=100, max_bullets=50)
            s1 = EnvSlot(env_id=0, conn=None, addr=("127.0.0.1", 1), player_id=1)
            s2 = EnvSlot(env_id=1, conn=None, addr=("127.0.0.1", 2), player_id=2)

            tracker.record_step(s1, {"position": [200.0, 200.0], "rotation": 0.0, "ammo": 5}, done=False)
            tracker.record_step(s1, {"position": [220.0, 200.0], "rotation": 0.0, "ammo": 4}, done=False)
            tracker.record_step(s2, {"position": [1000.0, 500.0], "rotation": 3.14, "ammo": 5}, done=False)
            tracker.record_step(s2, {"position": [980.0, 500.0], "rotation": 3.14, "ammo": 4}, done=False)
            tracker.record_step(s2, {}, done=True)

            self.assertEqual(len(tracker.p1_positions), 2)
            self.assertEqual(len(tracker.p2_positions), 2)
            self.assertEqual(len(tracker.p1_bullet_paths), 1)
            self.assertEqual(len(tracker.p2_bullet_paths), 1)
            self.assertEqual(tracker.matches, 1)

            out_path = tracker.export(iteration=50, source_label="Test Iter 50", reset_after=True)
            self.assertIsNotNone(out_path)
            self.assertTrue(os.path.isfile(out_path))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "heatmap_latest.html")))
            self.assertFalse(tracker.has_data())

    def test_training_heatmap_tracker_multi_map_exports_dashboard_and_history(self):
        project_dir = os.path.abspath(os.path.join(AI_DIR, ".."))
        scenes = ["Scenes/level.tscn", "Scenes/Maps/map_maze_labyrinth.tscn"]
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = TrainingHeatmapTracker(
                out_dir=tmpdir,
                max_positions=200,
                max_bullets=100,
                scenes=scenes,
                project_dir=project_dir,
            )
            s_env0 = EnvSlot(env_id=0, conn=None, addr=("127.0.0.1", 1), player_id=2, godot_env_id=0)
            s_env1 = EnvSlot(env_id=1, conn=None, addr=("127.0.0.1", 2), player_id=2, godot_env_id=1)

            tracker.record_step(s_env0, {"position": [500.0, 300.0], "rotation": 0.0, "ammo": 5}, done=False)
            tracker.record_step(s_env0, {"position": [520.0, 300.0], "rotation": 0.0, "ammo": 4}, done=False)
            tracker.record_step(s_env0, {}, done=True)
            tracker.record_step(s_env1, {"position": [640.0, 360.0], "rotation": 1.5, "ammo": 5}, done=False)
            tracker.record_step(s_env1, {"position": [640.0, 380.0], "rotation": 1.5, "ammo": 4}, done=False)
            tracker.record_step(s_env1, {}, done=True)

            out_path = tracker.export(iteration=50, source_label="MultiMap Test", reset_after=True, write_snapshot=True)
            self.assertTrue(os.path.isfile(out_path))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "heatmap_latest.html")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "maps", "heatmap_level.html")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "maps", "heatmap_map_maze_labyrinth.html")))
            hist_path = os.path.join(tmpdir, "summary_history.json")
            self.assertTrue(os.path.isfile(hist_path))
            with open(hist_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            self.assertEqual(len(hist), 1)
            self.assertEqual(len(hist[0]["maps"]), 2)
            self.assertEqual(hist[0]["total_matches"], 2)


class Stage4AndPipelineTests(unittest.TestCase):
    def test_behavioral_probe_and_temperature(self):
        m_v2 = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=32)
        probe_v2 = run_behavioral_probe(m_v2, obs_version="v2", action_mode="discrete_sep")
        self.assertTrue(probe_v2["supported"])
        self.assertEqual(len(probe_v2["scenarios"]), 6)

        m_v3 = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V3, hidden_dim=32)
        probe_v3 = run_behavioral_probe(m_v3, obs_version="v3", action_mode="discrete_sep", frame_stack=3)
        self.assertTrue(probe_v3["supported"])
        self.assertEqual(len(probe_v3["scenarios"]), 6)

        # Kiểm tra tham số temperature chạy ổn định
        s = torch.randn(4, FEATURE_DIM_V2)
        a_hi, lp_hi, v_hi = m_v2.get_action(s, deterministic=False, temperature=1.3)
        self.assertEqual(a_hi.shape, (4, 2))
        self.assertEqual(lp_hi.shape, (4,))
        self.assertEqual(v_hi.shape, (4,))

    def test_pipeline_commands_state_and_difficulty_packaging(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = os.path.join(tmpdir, "checkpoints")
            models_dir = os.path.join(tmpdir, "Models")
            os.makedirs(ckpt_dir, exist_ok=True)

            s0 = os.path.join(ckpt_dir, "best_rl_sep.pt")
            s1 = os.path.join(ckpt_dir, "best_rl_stage1.pt")
            s2 = os.path.join(ckpt_dir, "best_rl_stage2.pt")
            s3 = os.path.join(ckpt_dir, "best_rl_stage3.pt")

            m_v2 = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V2, hidden_dim=32)
            m_v3 = SeparateDiscreteActorCriticTank(state_dim=FEATURE_DIM_V3, hidden_dim=32)
            torch.save({"model_state_dict": m_v2.state_dict(), "obs_version": "v2", "action_mode": "discrete_sep", "hidden_dim": 32}, s0)
            torch.save({"model_state_dict": m_v2.state_dict(), "obs_version": "v2", "action_mode": "discrete_sep", "hidden_dim": 32}, s1)
            torch.save({"model_state_dict": m_v2.state_dict(), "obs_version": "v2", "action_mode": "discrete_sep", "hidden_dim": 32}, s2)
            torch.save({"model_state_dict": m_v3.state_dict(), "obs_version": "v3", "frame_stack": 3, "action_mode": "discrete_sep", "hidden_dim": 32}, s3)

            args = parse_pipeline_args([
                "--profile", "m1",
                "--num_envs", "4",
                "--checkpoints_dir", ckpt_dir,
                "--models_dir", models_dir,
                "--stage0_ckpt", s0,
                "--dry_run",
            ])
            plan = build_stage_commands(args)
            self.assertIn("SHAPED_V7", plan["1"]["train_cmd"])
            self.assertNotIn("--mask_shoot_without_los", plan["1"]["train_cmd"])
            self.assertEqual(len(plan["2"]["blocks"]), 2)  # 600 / 300 = 2 chặng
            self.assertIn("--self_play", plan["2"]["blocks"][0]["train_cmd"])
            self.assertIn("SHAPED_V8", plan["2"]["blocks"][0]["train_cmd"])
            self.assertIn("v3", plan["3"]["train_cmd"])
            self.assertIn("--dynamic_timeout", plan["3"]["train_cmd"])
            self.assertIn("--general_spawn", plan["3"]["train_cmd"])

            state_file = os.path.join(ckpt_dir, "pipeline_state.json")
            st = load_pipeline_state(state_file)
            st["completed_stages"].append("0_verify")
            save_pipeline_state(state_file, st)
            st2 = load_pipeline_state(state_file)
            self.assertIn("0_verify", st2["completed_stages"])

            manifest = package_difficulties(
                s0, s1, s2, s3, models_dir,
                stage_results={"2": {"best_stage3_bot_win_rate": 0.75}, "3": {"stage3_bot_win_rate": 0.80}},
            )
            manifest_path = os.path.join(models_dir, "ai_difficulties.json")
            self.assertTrue(os.path.isfile(manifest_path))
            self.assertEqual(manifest["easy"]["temperature"], 1.3)
            self.assertFalse(manifest["easy"]["deterministic"])
            self.assertTrue(manifest["hard"]["deterministic"])

            hard_cfg = resolve_difficulty_settings("hard", manifest_path=manifest_path)
            hard_abs = os.path.abspath(os.path.join(AI_DIR, hard_cfg["weights"]))
            loaded_model, obs_ver, act_mode, f_stack = load_trained_rl_model(hard_abs)
            self.assertEqual((obs_ver, act_mode, f_stack), ("v3", "discrete_sep", 3))
            self.assertIsInstance(loaded_model, SeparateDiscreteActorCriticTank)

    def test_resolve_training_scenes_multi_map(self):
        project_dir = os.path.abspath(os.path.join(AI_DIR, ".."))
        self.assertEqual(resolve_training_scenes(None, project_dir), ["Scenes/level.tscn"])
        all_scenes = resolve_training_scenes("all", project_dir)
        self.assertEqual(all_scenes[0], "Scenes/level.tscn")
        self.assertGreaterEqual(len(all_scenes), 7)
        self.assertIn("Scenes/Maps/map_cross.tscn", all_scenes)
        self.assertIn("Scenes/Maps/map_pillars.tscn", all_scenes)
        self.assertIn("Scenes/Maps/map_corridors.tscn", all_scenes)
        self.assertIn("Scenes/Maps/map_open_cover.tscn", all_scenes)
        self.assertIn("Scenes/Maps/map_maze_labyrinth.tscn", all_scenes)
        self.assertIn("Scenes/Maps/map_maze_zigzag.tscn", all_scenes)

        subset = resolve_training_scenes("level,map_cross,map_pillars", project_dir)
        self.assertEqual(
            subset,
            [
                "Scenes/level.tscn",
                "Scenes/Maps/map_cross.tscn",
                "Scenes/Maps/map_pillars.tscn",
            ],
        )

    def test_train_rl_accepts_shaped_v14(self):
        parsed = parse_train_args(["--reward_profile", "SHAPED_V14"])
        self.assertEqual(parsed.reward_profile, "SHAPED_V14")
        self.assertIsNone(parsed.entropy_start)
        parsed_ent = parse_train_args(["--reward_profile", "SHAPED_V14", "--entropy_start", "0.012"])
        self.assertAlmostEqual(parsed_ent.entropy_start, 0.012)
        parsed_v15 = parse_train_args(["--reward_profile", "SHAPED_V15"])
        self.assertEqual(parsed_v15.reward_profile, "SHAPED_V15")
        self.assertAlmostEqual(parsed_v15.pool_max_timeout, 0.15)
        self.assertAlmostEqual(parsed_v15.pool_min_wr, 0.35)

    def test_pool_quality_gate_blocks_high_timeout_or_low_wr(self):
        self.assertTrue(should_save_pool_snapshot(timeout_rate=0.0, win_rate=0.70, num_episodes=50))
        self.assertTrue(should_save_pool_snapshot(timeout_rate=0.14, win_rate=0.40, num_episodes=20))
        self.assertFalse(should_save_pool_snapshot(timeout_rate=0.68, win_rate=0.14, num_episodes=50))
        self.assertFalse(should_save_pool_snapshot(timeout_rate=0.20, win_rate=0.55, num_episodes=50))
        self.assertFalse(should_save_pool_snapshot(timeout_rate=0.0, win_rate=0.25, num_episodes=50))
        self.assertFalse(should_save_pool_snapshot(timeout_rate=0.0, win_rate=0.80, num_episodes=5))


if __name__ == "__main__":
    unittest.main()
