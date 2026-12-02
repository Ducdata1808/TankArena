import unittest
from unittest.mock import patch

from AI.device_utils import get_device, resolve_training_profile


class GetDeviceTests(unittest.TestCase):
    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=True)
    @patch("AI.device_utils.torch.cuda.is_available", return_value=True)
    def test_prefers_cuda_when_cuda_and_mps_are_available(self, _, __):
        self.assertEqual(get_device().type, "cuda")

    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=True)
    @patch("AI.device_utils.torch.cuda.is_available", return_value=False)
    def test_uses_mps_when_cuda_is_unavailable(self, _, __):
        self.assertEqual(get_device().type, "mps")

    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=False)
    @patch("AI.device_utils.torch.cuda.is_available", return_value=False)
    def test_falls_back_to_cpu_when_no_accelerator_is_available(self, _, __):
        self.assertEqual(get_device().type, "cpu")

    @patch("AI.device_utils.torch.cuda.is_available", return_value=False)
    def test_raises_when_cuda_requested_but_unavailable(self, _):
        with self.assertRaises(RuntimeError):
            get_device("cuda")

    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=False)
    def test_raises_when_mps_requested_but_unavailable(self, _):
        with self.assertRaises(RuntimeError):
            get_device("mps")


class TrainingProfileTests(unittest.TestCase):
    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=False)
    @patch("AI.device_utils.torch.cuda.is_available", return_value=True)
    def test_auto_selects_rtx4060ti_profile_on_cuda(self, _, __):
        profile = resolve_training_profile("auto")
        self.assertEqual(profile.name, "rtx4060ti")
        self.assertEqual(profile.device.type, "cuda")
        self.assertEqual(profile.imitation_batch_size, 256)
        self.assertEqual(profile.rl_rollout_steps, 2048)
        self.assertEqual(profile.rl_num_envs, 8)
        self.assertEqual(profile.godot_time_scale, 8.0)
        self.assertTrue(profile.pin_memory)
        self.assertTrue(profile.enable_tf32)

    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=True)
    @patch("AI.device_utils.torch.cuda.is_available", return_value=False)
    def test_auto_selects_m1_profile_on_mps(self, _, __):
        profile = resolve_training_profile("auto")
        self.assertEqual(profile.name, "m1")
        self.assertEqual(profile.device.type, "mps")
        self.assertEqual(profile.imitation_batch_size, 64)
        self.assertEqual(profile.rl_rollout_steps, 1024)
        self.assertEqual(profile.rl_num_envs, 4)
        self.assertEqual(profile.godot_time_scale, 6.0)
        self.assertEqual(profile.num_workers, 0)
        self.assertFalse(profile.pin_memory)
        self.assertFalse(profile.enable_tf32)

    @patch("AI.device_utils.torch.backends.mps.is_available", return_value=True)
    @patch("AI.device_utils.torch.cuda.is_available", return_value=False)
    def test_m1_profile_can_override_device_to_cpu(self, _, __):
        profile = resolve_training_profile("m1", preferred_device="cpu")
        self.assertEqual(profile.name, "m1")
        self.assertEqual(profile.device.type, "cpu")
        self.assertEqual(profile.imitation_batch_size, 64)


if __name__ == "__main__":
    unittest.main()
