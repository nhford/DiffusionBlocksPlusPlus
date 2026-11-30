import math
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from diffusion_blocks_plus_plus.llama import decoding
from diffusion_blocks_plus_plus.llama.model import LlamaDiTConfig, LlamaDiTForCausalLM
from diffusion_blocks_plus_plus.llama.noise_level_manager import NoiseLevelDistribution

SAMPLERS = ("karras_euler", "karras_heun", "karras_midpoint", "dpmpp_2m", "dpmpp_2s")


class TestPredictNoisyLogits(unittest.TestCase):
    def test_wrapper_routing_conditioning_and_noisy_logits_only(self):
        for mode in ("uniform", "per-token"):
            for lam in (0.0, 1.25):
                for dtype in (torch.float32, torch.float16):
                    with self.subTest(mode=mode, lam=lam, dtype=dtype):
                        model = Mock()
                        model.timestep_conditioning = mode
                        model.get_block_from_lambda.return_value = 1
                        logits = torch.randn(2, 1, 6)
                        model.return_value = SimpleNamespace(logits=logits)
                        result = decoding.predict_noisy_logits(
                            model,
                            torch.randn(2, 3, 4, dtype=dtype),
                            torch.randn(2, 1, 4, dtype=dtype),
                            torch.zeros(2, 1, 4, 4, dtype=dtype),
                            torch.arange(4).expand(2, 4),
                            lam,
                            torch.device("cpu"),
                        )
                        self.assertIs(result, logits)
                        model.get_block_from_lambda.assert_called_once_with(lam)
                        model.set_primary_device.assert_called_once_with(
                            torch.device("cpu")
                        )
                        model.eval.assert_called_once()
                        kwargs = model.call_args.kwargs
                        expected = torch.full((2, 1), lam, dtype=dtype)
                        if mode == "per-token":
                            expected = torch.cat(
                                [torch.zeros(2, 3, dtype=dtype), expected], dim=1
                            )
                        torch.testing.assert_close(kwargs["lam"], expected)
                        self.assertEqual(kwargs["inputs_embeds"].shape, (2, 4, 4))
                        self.assertEqual(kwargs["block_idx"], 1)
                        self.assertEqual(kwargs["logits_to_keep"], 1)
                        self.assertFalse(kwargs["use_cache"])


class TestDenoiseNextToken(unittest.TestCase):
    def test_constant_variance_karras_updates_and_prompt_metadata(self):
        input_ids = torch.tensor([[1, 2, 0], [1, 2, 3]])
        token_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        original_mask = token_mask.clone()
        embedding = torch.nn.Embedding(6, 4)
        model = SimpleNamespace(
            input_embedding=embedding,
            embed_input_ids=embedding,
            set_primary_device=Mock(),
            eval=Mock(),
            embed_output_logits=Mock(return_value=torch.full((2, 1, 4), 2.0)),
        )
        schedule = Mock()
        lambdas = [-math.log(3.0), 0.0, -math.log(0.25)]
        schedule.get_discrete_lambdas.return_value = lambdas
        observations = []

        def predict(model, clean, noisy, attention, positions, lam, device):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(clean.requires_grad)
            self.assertEqual(noisy.shape, (2, 1, 4))
            self.assertEqual(attention.shape, (2, 1, 4, 4))
            self.assertEqual(device, input_ids.device)
            torch.testing.assert_close(
                positions, torch.tensor([[0, 1, -1, 2], [0, 1, 2, 3]])
            )
            # The unknown token sees every valid prompt token and itself.
            torch.testing.assert_close(
                torch.isfinite(attention[:, 0, -1]),
                torch.tensor([[True, True, False, True], [True, True, True, True]]),
            )
            self.assertTrue(torch.isneginf(attention[:, 0, :-1, -1]).all())
            observations.append((noisy.clone(), lam))
            logits = torch.zeros(2, 1, 6)
            logits[:, :, 4] = 1
            return logits

        with (
            patch.object(decoding, "predict_noisy_logits", side_effect=predict),
            patch.object(torch, "randn_like", return_value=torch.full((2, 1, 4), 0.5)),
        ):
            result = decoding.denoise_next_token(
                model, input_ids, token_mask, schedule, num_steps=3
            )

        schedule.get_discrete_lambdas.assert_called_once_with(3)
        model.set_primary_device.assert_called_once_with(input_ids.device)
        self.assertEqual(len(observations), 3)
        # Independent sigma-space Euler calculation, converted back to the
        # unit-variance input expected by the trained model at each level.
        x_initial = 0.5 * math.sqrt(1 + 3.0**2)
        x_first = x_initial + (x_initial - 2.0) / 3.0 * (1.0 - 3.0)
        x_second = x_first + (x_first - 2.0) * (0.25 - 1.0)
        expected_values = [
            0.5,
            x_first / math.sqrt(2),
            x_second / math.sqrt(1 + 0.25**2),
        ]
        for (noisy, lam), expected, expected_lam in zip(
            observations, expected_values, lambdas
        ):
            torch.testing.assert_close(noisy, torch.full_like(noisy, expected))
            self.assertAlmostEqual(lam, expected_lam)
        self.assertEqual(model.embed_output_logits.call_count, 2)
        torch.testing.assert_close(result, torch.tensor([[4], [4]]))
        torch.testing.assert_close(token_mask, original_mask)

    def test_invalid_prompts_and_step_counts(self):
        model = Mock()
        schedule = Mock()
        invalid_inputs = [
            (torch.tensor([1, 2]), torch.tensor([1, 1])),
            (torch.tensor([[1, 2]]), torch.tensor([[1]])),
            (torch.tensor([[0, 0]]), torch.tensor([[0, 0]])),
            (torch.empty((1, 0), dtype=torch.long), torch.empty((1, 0))),
            (torch.empty((0, 2), dtype=torch.long), torch.empty((0, 2))),
        ]
        for input_ids, token_mask in invalid_inputs:
            with (
                self.subTest(shape=input_ids.shape, mask=token_mask.shape),
                self.assertRaises(ValueError),
            ):
                decoding.denoise_next_token(model, input_ids, token_mask, schedule)
        for num_steps in (0, -1, 2.5, True):
            with (
                self.subTest(num_steps=num_steps),
                self.assertRaisesRegex(ValueError, "num_steps"),
            ):
                decoding.denoise_next_token(
                    model,
                    torch.tensor([[1]]),
                    torch.tensor([[1]]),
                    schedule,
                    num_steps=num_steps,
                )
        model.embed_input_ids.assert_not_called()

    def test_real_model_with_padding_and_timestep_embeddings(self):
        self._check_real_model_decoding(torch.device("cpu"), num_blocks=1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for block switching")
    def test_real_model_with_cuda_block_switching(self):
        self._check_real_model_decoding(
            torch.device("cuda", torch.cuda.current_device()), num_blocks=2
        )

    def _check_real_model_decoding(self, device, num_blocks):
        schedule = NoiseLevelDistribution()
        for embed_timesteps, conditioning in (
            (False, "uniform"),
            (True, "uniform"),
            (True, "per-token"),
        ):
            with self.subTest(
                embed_timesteps=embed_timesteps, conditioning=conditioning
            ):
                config = LlamaDiTConfig(
                    vocab_size=16,
                    hidden_size=24,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    num_blocks=num_blocks,
                    use_timestep_embedding=embed_timesteps,
                    block_boundaries=schedule.get_block_lambdas(num_blocks),
                    timestep_conditioning=conditioning,
                )
                model = LlamaDiTForCausalLM(config)
                self.addCleanup(model.save_path.cleanup)
                original_state = {
                    key: value.clone() for key, value in model.state_dict().items()
                }

                def check_prediction(module, args, output):
                    self.assertEqual(output.logits.shape[1:], (1, 16))
                    self.assertTrue(torch.isfinite(output.logits).all())
                    self.assertIsNone(output.past_key_values)

                for block in model.blocks:
                    handle = block.register_forward_hook(check_prediction)
                    self.addCleanup(handle.remove)
                for ids, mask in (
                    ([[1]], [[1]]),
                    ([[1, 2, 3], [1, 2, 0]], [[1, 1, 1], [1, 1, 0]]),
                    ([[0, 1, 2]], [[0, 1, 1]]),
                ):
                    with self.subTest(mask=mask):
                        input_ids = torch.tensor(ids, device=device)
                        token_mask = torch.tensor(mask, device=device)
                        result = decoding.denoise_next_token(
                            model, input_ids, token_mask, schedule, num_steps=3
                        )
                        self.assertEqual(result.shape, (len(ids), 1))
                        self.assertEqual(result.device, device)
                        self.assertEqual(result.dtype, torch.long)
                        self.assertTrue(((result >= 0) & (result < 16)).all())
                        self.assertFalse(result.requires_grad)

                input_ids = torch.tensor([[1, 2, 0], [0, 1, 2]], device=device)
                token_mask = torch.tensor([[1, 1, 0], [0, 1, 1]], device=device)
                for sampler in SAMPLERS:
                    with self.subTest(sampler=sampler):
                        result = decoding.generate(
                            model,
                            input_ids,
                            token_mask,
                            schedule,
                            max_new_tokens=2,
                            num_steps=3,
                            sampler=sampler,
                        )
                        self.assertEqual(result.shape, (2, 5))
                        self.assertEqual(result.device, device)
                        self.assertEqual(result.dtype, torch.long)
                        torch.testing.assert_close(result[:, :3], input_ids)
                        self.assertTrue(((result >= 0) & (result < 16)).all())
                        for key, value in model.state_dict().items():
                            torch.testing.assert_close(
                                value.cpu(), original_state[key].cpu()
                            )

    def test_one_noise_level_only_makes_final_prediction(self):
        embedding = torch.nn.Embedding(6, 4)
        model = SimpleNamespace(
            embed_input_ids=embedding,
            set_primary_device=Mock(),
            eval=Mock(),
            embed_output_logits=Mock(),
        )
        schedule = Mock()
        schedule.get_discrete_lambdas.return_value = [0.0]
        with patch.object(
            decoding, "predict_noisy_logits", return_value=torch.tensor([[[0.0, 1.0]]])
        ) as predict:
            result = decoding.denoise_next_token(
                model, torch.tensor([[1]]), torch.tensor([[1]]), schedule, num_steps=1
            )
        predict.assert_called_once()
        model.embed_output_logits.assert_not_called()
        torch.testing.assert_close(result, torch.tensor([[1]]))

    def test_generation_after_checkpoint_roundtrip(self):
        schedule = NoiseLevelDistribution()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        num_blocks = 2 if device.type == "cuda" else 1
        config = LlamaDiTConfig(
            vocab_size=16,
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_blocks=num_blocks,
            timestep_conditioning="per-token",
            block_boundaries=schedule.get_block_lambdas(num_blocks),
        )
        model = LlamaDiTForCausalLM(config)
        self.addCleanup(model.save_path.cleanup)
        ids = torch.tensor([[1, 2]], device=device)
        mask = torch.tensor([[1, 1]], device=device)
        with tempfile.TemporaryDirectory() as checkpoint:
            model.save_pretrained(checkpoint)
            loaded = LlamaDiTForCausalLM.from_pretrained(checkpoint)
            self.addCleanup(loaded.save_path.cleanup)
            torch.manual_seed(7)
            expected = decoding.generate(
                model, ids, mask, schedule, max_new_tokens=3, num_steps=3
            )
            torch.manual_seed(7)
            actual = decoding.generate(
                loaded, ids, mask, schedule, max_new_tokens=3, num_steps=3
            )
        torch.testing.assert_close(actual, expected)


class TestGenerate(unittest.TestCase):
    def test_token_limit_and_growing_context(self):
        input_ids = torch.tensor([[0, 1, 2], [1, 3, 0]])
        token_mask = torch.tensor([[0, 1, 1], [1, 1, 0]])
        original_ids, original_mask = input_ids.clone(), token_mask.clone()
        model, schedule = Mock(), Mock()
        predictions = [torch.tensor([[4], [5]]), torch.tensor([[6], [7]])]
        observations = []

        def denoise(model_arg, ids, mask, schedule_arg, *, num_steps, sampler):
            self.assertIs(model_arg, model)
            self.assertIs(schedule_arg, schedule)
            self.assertEqual(num_steps, 3)
            self.assertEqual(sampler, "dpmpp_2m")
            self.assertFalse(torch.is_grad_enabled())
            observations.append((ids.clone(), mask.clone()))
            return predictions[len(observations) - 1]

        with patch.object(decoding, "denoise_next_token", side_effect=denoise):
            result = decoding.generate(
                model,
                input_ids,
                token_mask,
                schedule,
                max_new_tokens=2,
                num_steps=3,
                sampler="dpmpp_2m",
            )

        torch.testing.assert_close(
            result, torch.tensor([[0, 1, 2, 4, 6], [1, 3, 0, 5, 7]])
        )
        torch.testing.assert_close(observations[0][0], original_ids)
        torch.testing.assert_close(observations[0][1], original_mask)
        torch.testing.assert_close(observations[1][0], result[:, :-1])
        torch.testing.assert_close(
            observations[1][1], torch.tensor([[0, 1, 1, 1], [1, 1, 0, 1]])
        )
        torch.testing.assert_close(input_ids, original_ids)
        torch.testing.assert_close(token_mask, original_mask)

    def test_staggered_eos_and_padding_masks(self):
        for pad_id in (0, 9):
            for mask_dtype in (torch.long, torch.bool, torch.float32):
                with self.subTest(pad_id=pad_id, mask_dtype=mask_dtype):
                    input_ids = torch.tensor([[1, 0], [1, 2]])
                    token_mask = torch.tensor([[1, 0], [1, 1]], dtype=mask_dtype)
                    # Row 0 finishes immediately; row 1 finishes on step 3.
                    predictions = [
                        torch.tensor([[9], [3]]),
                        torch.tensor([[5], [4]]),
                        torch.tensor([[6], [9]]),
                    ]
                    with patch.object(
                        decoding, "denoise_next_token", side_effect=predictions
                    ) as denoise:
                        result = decoding.generate(
                            Mock(),
                            input_ids,
                            token_mask,
                            Mock(),
                            max_new_tokens=5,
                            eos_token_id=9,
                            pad_token_id=pad_id,
                        )
                    self.assertEqual(denoise.call_count, 3)
                    torch.testing.assert_close(
                        result,
                        torch.tensor([[1, 0, 9, pad_id, pad_id], [1, 2, 3, 4, 9]]),
                    )
                    # EOS stays visible; later padding is hidden, including
                    # when the two special tokens share the same ID.
                    torch.testing.assert_close(
                        denoise.call_args_list[2].args[2],
                        torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1]], dtype=mask_dtype),
                    )
                    self.assertEqual(
                        denoise.call_args_list[0].kwargs,
                        {"num_steps": 10, "sampler": "karras_euler"},
                    )

    def test_simultaneous_eos_needs_no_padding(self):
        with patch.object(
            decoding, "denoise_next_token", return_value=torch.tensor([[9], [9]])
        ) as denoise:
            result = decoding.generate(
                Mock(),
                torch.tensor([[9], [1]]),
                torch.ones((2, 1), dtype=torch.long),
                Mock(),
                max_new_tokens=5,
                eos_token_id=9,
            )
        denoise.assert_called_once()
        torch.testing.assert_close(result, torch.tensor([[9, 9], [1, 9]]))

    def test_missing_padding_id_only_fails_when_padding_is_needed(self):
        for max_new_tokens in (1, 2):
            with (
                self.subTest(max_new_tokens=max_new_tokens),
                patch.object(
                    decoding,
                    "denoise_next_token",
                    return_value=torch.tensor([[9], [3]]),
                ) as denoise,
            ):
                args = (Mock(), torch.tensor([[1], [2]]), torch.ones((2, 1)), Mock())
                if max_new_tokens == 1:
                    result = decoding.generate(
                        *args, max_new_tokens=max_new_tokens, eos_token_id=9
                    )
                    torch.testing.assert_close(result, torch.tensor([[1, 9], [2, 3]]))
                else:
                    with self.assertRaisesRegex(ValueError, "pad_token_id"):
                        decoding.generate(
                            *args, max_new_tokens=max_new_tokens, eos_token_id=9
                        )
                denoise.assert_called_once()

    def test_zero_tokens_skips_model_and_returns_prompt_copy(self):
        input_ids = torch.tensor([[1, 2]])
        with patch.object(decoding, "denoise_next_token") as denoise:
            result = decoding.generate(
                Mock(), input_ids, torch.ones_like(input_ids), Mock(), max_new_tokens=0
            )
        denoise.assert_not_called()
        torch.testing.assert_close(result, input_ids)
        result[0, 0] = 7
        self.assertEqual(input_ids[0, 0].item(), 1)

    def test_invalid_inputs_fail_before_denoising(self):
        invalid_prompts = [
            (torch.tensor([1, 2]), torch.tensor([1, 1])),
            (torch.tensor([[1, 2]]), torch.tensor([[1]])),
            (torch.tensor([[0, 0]]), torch.tensor([[0, 0]])),
            (torch.empty((1, 0), dtype=torch.long), torch.empty((1, 0))),
            (torch.empty((0, 2), dtype=torch.long), torch.empty((0, 2))),
            (torch.tensor([[1]]), torch.ones((1, 1), device="meta")),
        ]
        with patch.object(decoding, "denoise_next_token") as denoise:
            for ids, mask in invalid_prompts:
                with (
                    self.subTest(shape=ids.shape, mask_shape=mask.shape),
                    self.assertRaises(ValueError),
                ):
                    decoding.generate(Mock(), ids, mask, Mock(), max_new_tokens=1)
            for name, invalid_values in (
                ("max_new_tokens", (-1, 1.5, True)),
                ("num_steps", (0, -1, 2.5, True)),
                ("eos_token_id", (-1, 1.5, True)),
                ("pad_token_id", (-1, 1.5, True)),
            ):
                for value in invalid_values:
                    with self.subTest(name=name, value=value):
                        kwargs = {"max_new_tokens": 1, name: value}
                        with self.assertRaisesRegex(ValueError, name):
                            decoding.generate(
                                Mock(),
                                torch.tensor([[1]]),
                                torch.tensor([[1]]),
                                Mock(),
                                **kwargs,
                            )
            denoise.assert_not_called()


if __name__ == "__main__":
    unittest.main()
