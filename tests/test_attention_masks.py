import pytest
import torch

from diffusion_blocks_plus_plus.llama.attention_masks import (
    build_decoding_attention_mask,
    build_diffusion_attention_mask,
    build_train_attention_mask,
)

I = float("-inf")


@pytest.mark.parametrize(
    ("clean_mask,clean_groupids,noisy_mask,noisy_groupids,expected"),
    [(torch.tensor([[1]]),
      torch.tensor([[0]]),
      torch.tensor([[1]]),
      torch.tensor([[1]]),
      torch.tensor([[[[0, I],
                      [0, 0]]]])),
     (torch.tensor([[1, 1]]),
      torch.tensor([[0, 1]]),
      torch.tensor([[0, 1]]),
      torch.tensor([[1, 2]]),
      torch.tensor([[[[0, I, I, I],
                      [0, 0, I, I],
                      [I, I, 0, I],
                      [0, 0, I, 0]]]]))],
)  # fmt: skip
def test_build_diffusion_attention_mask(
    clean_mask: torch.Tensor,
    clean_groupids: torch.Tensor,
    noisy_mask: torch.Tensor,
    noisy_groupids: torch.Tensor,
    expected: torch.Tensor,
):
    actual = build_diffusion_attention_mask(
        clean_mask,
        clean_groupids,
        noisy_mask,
        noisy_groupids,
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("token_mask,expected"),
    [(torch.tensor([[1, 1, 0, 0]]),
      torch.tensor([[[[0, I, I, I, I, I],
                      [0, 0, I, I, I, I],
                      [I, I, 0, I, I, I],
                      [0, I, I, 0, I, I],
                      [I, I, I, I, 0, I],
                      [I, I, I, I, I, 0]]]])),
     (torch.tensor([[1, 1, 1, 1, 1]]),
      torch.tensor([[[[0, I, I, I, I, I, I, I],
                      [0, 0, I, I, I, I, I, I],
                      [0, 0, 0, I, I, I, I, I],
                      [0, 0, 0, 0, I, I, I, I],
                      [0, I, I, I, 0, I, I, I],
                      [0, 0, I, I, I, 0, I, I],
                      [0, 0, 0, I, I, I, 0, I],
                      [0, 0, 0, 0, I, I, I, 0]]]]))]
)  # fmt: skip
def test_build_train_attention_mask(token_mask, expected):
    actual = build_train_attention_mask(token_mask)
    print(actual)
    print(expected)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([1, 1, 1], [[0, I, I], [0, 0, I], [0, 0, 0]]),
        ([1, 0, 1], [[0, I, I], [I, 0, I], [0, I, 0]]),
        ([0, 1, 1], [[0, I, I], [I, 0, I], [I, 0, 0]]),
    ],
)
def test_decoding_mask_with_padding(mask, expected):
    actual = build_decoding_attention_mask(torch.tensor([mask]))
    torch.testing.assert_close(actual, torch.tensor([[expected]], dtype=torch.float))


def test_decoding_mask_rejects_invalid_shape():
    with pytest.raises(ValueError, match="shape"):
        build_decoding_attention_mask(torch.ones(3))
