import torch


def mask_to_pos(mask: torch.Tensor) -> torch.Tensor:
    """Converts a 0-1 token mask into a corresponding position id tensor.

    Args:
        mask: A token mask with the shape `(B, S)` where `mask[i, j]` is `0` iff
            the `j`th token is padding and `1` otherwise.

    Returns:
        A position id tensor of shape `(B, S)` based on index 0, with padding
        tokens having position `-1`.
    """
    return (mask.cumsum(dim=1) * mask - 1).long()


def build_diffusion_attention_mask(
    clean_mask: torch.Tensor,
    clean_groupids: torch.Tensor,
    noisy_mask: torch.Tensor,
    noisy_groupids: torch.Tensor,
    dtype=torch.float,
) -> torch.Tensor:
    """Build the attention mask for auto-regressive DiffusionBlocks input
    given metadata about a clean and noisy sequence.

    Throughout the rest of this documentation, let
    `B` be the number of sequences in the current batch,
    `S_c` be the length of the clean sequence being processed, and
    `S_n` be the length of the noisy sequence being processed.

    This function builds a rank-4 attention mask that allows tokens to
    attend to themselves and unmasked tokens with lower indices, where 0
    represents attention values that should be allowed, and negative
    infinity represents attention values that are masked out.

    For more information on rank-4 attention masks, see
    https://github.com/huggingface/transformers/pull/27539

    Args:
    clean_mask: A shape `(B, S_c)` tensor containing 1 at locations in the
        clean sequence with non-padding tokens, and 0 at locations with
        padding tokens.
    clean_groupids: A shape `(B, S_c)` tensor containing group ids for
        the clean sequence.
    noisy_mask: A shape `(B, S_n)` tensor containing 1 at locations in the
        noisy sequence with non-padding tokens, and 0 at locations with
        padding.
    noisy_groupids: A shape `(B, S_n)` tensor containing group ids for
        the noisy sequence.
    dtype: The dtype of the attention matrix.


    Returns:
        A tensor of shape `(B, 1, (S_c + S_n), (S_c + S_n))` with the
        attention mask.
    """
    if not (
        len(clean_mask.shape) == 2
        and len(clean_groupids.shape) == 2
        and len(noisy_mask.shape) == 2
        and len(noisy_groupids.shape) == 2
        and clean_mask.shape == clean_groupids.shape
        and noisy_mask.shape == noisy_groupids.shape
        and clean_mask.shape[0] == noisy_mask.shape[0]
    ):
        raise ValueError(
            "Invalid shapes:\n"
            f"{clean_mask.shape=}\n"
            f"{clean_groupids.shape=}\n"
            f"{noisy_mask.shape=}\n"
            f"{noisy_groupids.shape=}"
        )

    if not (
        clean_mask.device
        == clean_groupids.device
        == noisy_mask.device
        == noisy_groupids.device
    ):
        raise ValueError(
            "All tensors must be on the same device. Got\n"
            f"{clean_mask.device=}\n"
            f"{clean_groupids.device=}\n"
            f"{noisy_mask.device=}\n"
            f"{noisy_groupids.device=}"
        )

    clean_mask = clean_mask.bool()
    noisy_mask = noisy_mask.bool()

    device = clean_mask.device
    B = clean_mask.shape[0]
    S_c = clean_mask.shape[1]
    S_n = noisy_mask.shape[1]

    clean_query_grp = clean_groupids[:, None, :, None]
    clean_key_grp = clean_groupids[:, None, None, :]

    noisy_query_grp = noisy_groupids[:, None, :, None]
    noisy_key_grp = noisy_groupids[:, None, None, :]

    # Compute the four quadrants of the attention mask.

    # Clean tokens can attend to tokens in the same or previous groups
    clean_to_clean = clean_query_grp >= clean_key_grp
    clean_to_clean = clean_to_clean & clean_mask[:, None, None, :]
    clean_to_clean = clean_to_clean & clean_mask[:, None, :, None]
    clean_to_clean = clean_to_clean.broadcast_to((B, 1, S_c, S_c))

    # Clean tokens can't attent to noisy tokens
    clean_to_noisy = torch.zeros((B, 1, S_c, S_n), dtype=torch.bool, device=device)

    # Noisy tokens can attend to clean tokens in previous groups
    noisy_to_clean = noisy_query_grp > clean_key_grp
    noisy_to_clean = noisy_to_clean & clean_mask[:, None, None, :]
    noisy_to_clean = noisy_to_clean & noisy_mask[:, None, :, None]
    noisy_to_clean = noisy_to_clean.broadcast_to((B, 1, S_n, S_c))

    # Noisy tokens can attend to noisy tokens in the same group
    noisy_to_noisy = noisy_query_grp == noisy_key_grp
    noisy_to_noisy = noisy_to_noisy & noisy_mask[:, None, None, :]
    noisy_to_noisy = noisy_to_noisy & noisy_mask[:, None, :, None]
    noisy_to_noisy = noisy_to_noisy.broadcast_to((B, 1, S_n, S_n))

    # Convert the quadrants into an attention matrix.
    attention_mask = torch.cat(
        [
            torch.cat([clean_to_clean, clean_to_noisy], dim=3),
            torch.cat([noisy_to_clean, noisy_to_noisy], dim=3),
        ],
        dim=2,
    )
    # Add diagonal for safety
    attention_mask = (
        attention_mask
        | torch.eye(S_c + S_n, dtype=torch.bool, device=device)[None, None, :, :]
    )
    # Convert into float tensor
    attention_mask = torch.where(attention_mask, 0, float("-inf")).to(dtype)

    return attention_mask


def build_bd3lm_train_attention_mask(token_mask: torch.Tensor, block_size: int):
    """Build the attention mask for auto-regressive DiffusionBlocks training.

    This implements a fixed block-size mask corresponding to the BD3-LM
    architecture from "Block Diffusion: Interpolating Between Autoregressive and
    Diffusion Language Models".

    Throughout the rest of this documentation, let
    `B` be the number of sequences in the current batch, and
    `S` be the length of the token sequence being processed.

    See `build_diffusion_attention_mask` for nore information.

    Args:
        token_mask: A shape `(B, S)` tensor containing 1 at locations with
            non-padding tokens, and 0 at locations with padding tokens.
        block_size: The size of the blocks to denoise.

    Returns:
        A tensor of shape `(B, 1, (S * 2 - 2), (S * 2 - 2))` with the
        attention mask.
    """
    if len(token_mask.shape) != 2:
        raise ValueError(f"Invalid token mask shape: {token_mask.shape=}")
    if block_size < 1:
        raise ValueError(f"Block size must be at least 1: {block_size=}")

    clean_mask = token_mask[:, :-1]
    # A noisy token is relevant iff it is non-padding and it is preceeded by a
    # non-padding token.
    noisy_mask = token_mask[:, 1:] & token_mask[:, :-1]
    positions = mask_to_pos(token_mask)
    groups = positions // block_size
    clean_groupids = groups[:, :-1]
    noisy_groupids = groups[:, 1:]

    return build_diffusion_attention_mask(
        clean_mask=clean_mask,
        clean_groupids=clean_groupids,
        noisy_mask=noisy_mask,
        noisy_groupids=noisy_groupids,
    )


def build_train_attention_mask(token_mask: torch.Tensor):
    """Build the attention mask for auto-regressive DiffusionBlocks training.

    Throughout the rest of this documentation, let
    `B` be the number of sequences in the current batch, and
    `S` be the length of the token sequence being processed.

    See `build_diffusion_attention_mask` for nore information.

    Args:
        token_mask: A shape `(B, S)` tensor containing 1 at locations with
            non-padding tokens, and 0 at locations with padding tokens.

    Returns:
        A tensor of shape `(B, 1, (S * 2 - 2), (S * 2 - 2))` with the
        attention mask.
    """
    return build_bd3lm_train_attention_mask(token_mask, 1)


def build_decoding_attention_mask(
    token_mask: torch.Tensor, noisy_length: int = 1, block_size: int = 1
):
    """Build a decoding mask for a clean prefix and one noisy block."""
    if len(token_mask.shape) != 2:
        raise ValueError(f"Invalid token mask shape: {token_mask.shape=}")
    if not 1 <= noisy_length <= token_mask.shape[1]:
        raise ValueError(f"Invalid noisy length: {noisy_length=}")

    clean_length = token_mask.shape[1] - noisy_length
    positions = mask_to_pos(token_mask)
    groups = positions // block_size

    return build_diffusion_attention_mask(
        token_mask[:, :clean_length],
        groups[:, :clean_length],
        token_mask[:, clean_length:],
        groups[:, clean_length:],
    )
