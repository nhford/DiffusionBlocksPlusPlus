import pytest
import torch

from diffusion_blocks_plus_plus.llama import decoding


@pytest.mark.parametrize("mask_dtype", [torch.long, torch.bool])
@pytest.mark.parametrize("pad_token_id", [0, 2])
@pytest.mark.parametrize("eos_position", [0, 1])
@pytest.mark.parametrize("max_new_tokens", [4, 5])
def test_finished_rows_stay_padded_across_blocks(
    monkeypatch, mask_dtype, pad_token_id, eos_position, max_new_tokens
):
    prompt = torch.tensor([[1, 3], [1, 4]])
    prompt_mask = torch.ones_like(prompt, dtype=mask_dtype)
    calls = []

    def denoise(model, input_ids, token_mask, noise_schedule, **kwargs):
        calls.append(
            (input_ids.clone(), token_mask.clone(), kwargs["active_mask"].clone())
        )
        if len(calls) == 1:
            first_row = [2, 7] if eos_position == 0 else [7, 2]
            return torch.tensor([first_row, [4, 5]])
        if len(calls) == 2:
            second_row = [2, 6] if max_new_tokens == 4 else [6, 7]
            # Even an inactive row can receive ordinary predictions.
            return torch.tensor([[8, 9], second_row])
        assert kwargs["block_length"] == 1
        return torch.tensor([[8], [2]])

    monkeypatch.setattr(decoding, "denoise_next_block", denoise)
    result = decoding.generate(
        None,
        prompt,
        prompt_mask,
        None,
        max_new_tokens=max_new_tokens,
        block_size=2,
        temperature=0.01,
        kv_cache={},
        eos_token_id=2,
        pad_token_id=pad_token_id,
    )

    first_row = [2] if eos_position == 0 else [7, 2]
    first_row += [pad_token_id] * (max_new_tokens - len(first_row))
    second_row = [4, 5, 2, pad_token_id] if max_new_tokens == 4 else [4, 5, 6, 7, 2]
    torch.testing.assert_close(result[:, :2], prompt)
    torch.testing.assert_close(result[:, 2:], torch.tensor([first_row, second_row]))
    assert len(calls) == (2 if max_new_tokens == 4 else 3)

    # The first EOS remains valid; only positions after it are padding.
    first_block_mask = [1, 0] if eos_position == 0 else [1, 1]
    expected_mask = torch.tensor(
        [[1, 1, *first_block_mask], [1, 1, 1, 1]], dtype=mask_dtype
    )
    torch.testing.assert_close(calls[1][1], expected_mask)
    for _, _, active_mask in calls[1:]:
        torch.testing.assert_close(active_mask, torch.tensor([False, True]))
    if max_new_tokens == 5:
        torch.testing.assert_close(
            calls[2][1][0],
            torch.tensor([1, 1, *first_block_mask, 0, 0], dtype=mask_dtype),
        )
    torch.testing.assert_close(prompt, torch.tensor([[1, 3], [1, 4]]))
    torch.testing.assert_close(prompt_mask, torch.ones_like(prompt, dtype=mask_dtype))


def test_block_generation_stops_when_all_rows_finish(monkeypatch):
    calls = []

    def denoise(*args, **kwargs):
        calls.append(kwargs)
        return torch.tensor([[7, 2], [8, 2]])

    monkeypatch.setattr(decoding, "denoise_next_block", denoise)
    prompt = torch.tensor([[1, 3], [1, 4]])
    result = decoding.generate(
        None,
        prompt,
        torch.ones_like(prompt),
        None,
        max_new_tokens=6,
        block_size=2,
        temperature=0.01,
        kv_cache={},
        eos_token_id=2,
    )
    assert len(calls) == 1
    torch.testing.assert_close(result, torch.tensor([[1, 3, 7, 2], [1, 4, 8, 2]]))


def test_block_generation_requires_padding_for_staggered_eos(monkeypatch):
    monkeypatch.setattr(
        decoding,
        "denoise_next_block",
        lambda *args, **kwargs: torch.tensor([[7, 2], [8, 9]]),
    )
    prompt = torch.tensor([[1, 3], [1, 4]])
    with pytest.raises(ValueError, match="pad_token_id is required"):
        decoding.generate(
            None,
            prompt,
            torch.ones_like(prompt),
            None,
            max_new_tokens=4,
            block_size=2,
            temperature=0.01,
            kv_cache={},
            eos_token_id=2,
        )
