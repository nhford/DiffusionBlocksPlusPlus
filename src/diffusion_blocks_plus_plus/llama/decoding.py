import torch
from tqdm import tqdm
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .attention_masks import build_decoding_attention_mask, mask_to_pos
from .data import build_lambdas
from .samplers import sample


@torch.no_grad()
def predict_noisy_logits(
    model,
    clean_embeddings,
    noisy_embeddings,
    attention_mask,
    position_ids,
    lam,
    device,
    kv_cache: dict[float | int, DynamicCache],
):
    """Predict clean token logits from constant-variance noisy embeddings."""
    model.set_primary_device(device)
    model.eval()
    block_idx = model.get_block_from_lambda(lam)
    key = lam if model.timestep_conditioning == "uniform" else block_idx
    cache = kv_cache.setdefault(key, DynamicCache())
    cached_length = cache.get_seq_length()
    clean_embeddings = clean_embeddings[:, cached_length:]
    inputs_embeds = torch.cat([clean_embeddings, noisy_embeddings], dim=1)
    lambdas = build_lambdas(
        inputs_embeds,
        lam,
        model.timestep_conditioning,
        clean_length=clean_embeddings.shape[1],
    )
    # Select using the scalar noise level, independently of the clean-token
    # conditioning marker (0) and embedding dtype rounding at boundaries.
    block_idx = model.get_block_from_lambda(lam)
    outputs: CausalLMOutputWithPast = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask[:, :, cached_length:],
        position_ids=position_ids[:, cached_length:],
        cache_position=torch.arange(
            cached_length, cached_length + inputs_embeds.shape[1], device=device
        ),
        lam=lambdas,
        block_idx=block_idx,
        logits_to_keep=noisy_embeddings.shape[1],
        use_cache=True,
        past_key_values=cache,
    )
    # Keep the clean KV and discard the noisy block's, which is rewritten at
    # the same positions on the next call.
    cache.crop(cached_length + clean_embeddings.shape[1])
    logits = outputs.logits
    assert logits is not None
    return logits


@torch.no_grad()
def denoise_next_block(
    model,
    input_ids: torch.Tensor,
    token_mask: torch.Tensor,
    noise_schedule,
    *,
    block_size: int = 1,
    block_length: int | None = None,
    active_mask: torch.Tensor | None = None,
    num_steps: int = 10,
    sampler: str = "karras_euler",
    temperature: float,
    kv_cache: dict[float | int, DynamicCache],
) -> torch.Tensor:
    """Denoise the next token block and return greedy IDs [B, block_length].

    input_ids and token_mask describe only the known prompt, with shape [B, L].
    Active prompt lengths must end at a block boundary. All tokens in the next
    block are denoised jointly and can attend to each other.
    """
    if input_ids.ndim != 2 or token_mask.shape != input_ids.shape:
        raise ValueError("input_ids and token_mask must have the same shape [B, L]")
    if input_ids.device != token_mask.device:
        raise ValueError("input_ids and token_mask must be on the same device")
    if input_ids.shape[0] == 0 or not token_mask.bool().any(dim=1).all():
        raise ValueError("Each prompt must contain at least one valid token")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError("num_steps must be an integer of at least 1")
    if block_length is None:
        block_length = block_size
    if type(block_length) is not int or not 1 <= block_length <= block_size:
        raise ValueError("block_length must be between 1 and block_size")

    if active_mask is None:
        active_mask = torch.ones(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )
    if (
        active_mask.shape != (input_ids.shape[0],)
        or active_mask.device != input_ids.device
    ):
        raise ValueError("active_mask must have shape [B] on the input device")
    valid_lengths = token_mask.bool().sum(dim=1)
    if (valid_lengths[active_mask.bool()] % block_size != 0).any():
        raise ValueError("Active prompt lengths must be divisible by block_size")

    device = input_ids.device
    model.set_primary_device(device)
    model.eval()
    clean_embeddings = model.embed_input_ids(input_ids)
    batch_size = input_ids.shape[0]

    noisy_mask = (
        active_mask[:, None].expand(batch_size, block_length).to(dtype=token_mask.dtype)
    )
    combined_mask = torch.cat([token_mask, noisy_mask], dim=1)
    position_ids = mask_to_pos(combined_mask)
    attention_mask = build_decoding_attention_mask(
        combined_mask, noisy_length=block_length, block_size=block_size
    ).to(dtype=clean_embeddings.dtype)

    lambdas = noise_schedule.get_discrete_lambdas(num_steps)
    if block_length == 1:
        noisy_embeddings = torch.randn_like(clean_embeddings[:, :1, :])
    else:
        noisy_embeddings = torch.randn(
            (batch_size, block_length, clean_embeddings.shape[-1]),
            dtype=clean_embeddings.dtype,
            device=device,
        )

    def get_logits(noisy: torch.Tensor, lam: float) -> torch.Tensor:
        return predict_noisy_logits(
            model,
            clean_embeddings,
            noisy,
            attention_mask,
            position_ids,
            lam,
            device,
            kv_cache,
        )

    def data_prediction(noisy: torch.Tensor, lam: float) -> torch.Tensor:
        return model.embed_output_logits(get_logits(noisy, lam) / temperature)

    noisy_embeddings = sample(
        noisy_embeddings, lambdas, data_prediction, sampler=sampler
    )
    return get_logits(noisy_embeddings, lambdas[-1]).argmax(dim=-1)


def denoise_next_token(
    model,
    input_ids: torch.Tensor,
    token_mask: torch.Tensor,
    noise_schedule,
    *,
    num_steps: int = 10,
    sampler: str = "karras_euler",
    temperature: float,
    kv_cache: dict[float | int, DynamicCache],
) -> torch.Tensor:
    """Denoise one next token per prompt."""
    return denoise_next_block(
        model,
        input_ids,
        token_mask,
        noise_schedule,
        block_size=1,
        num_steps=num_steps,
        sampler=sampler,
        temperature=temperature,
        kv_cache=kv_cache,
    )


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    token_mask: torch.Tensor,
    noise_schedule,
    *,
    max_new_tokens: int,
    block_size: int = 1,
    num_steps: int = 10,
    sampler: str = "karras_euler",
    temperature: float,
    kv_cache: dict[float | int, DynamicCache],
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> torch.Tensor:
    """Generate a continuation by denoising one block at a time.

    input_ids and token_mask describe the known prompt with shape [B, L].
    Each row needs a valid token; use BOS for an empty text prompt.
    max_new_tokens limits continuation length; block_size controls the number
    of tokens denoised jointly; num_steps counts log-SNR levels per block.
    Inputs are not modified. Active prompt lengths must align to block_size.

    If eos_token_id is provided, stop each row at its first generated EOS.
    pad_token_id is required if a row finishes before the rest of the batch
    and more tokens are generated. It may equal eos_token_id.

    Return prompt plus continuation IDs, including original prompt padding and
    padding for rows that finish early. A final partial block is supported.
    max_new_tokens=0 returns a copy of the prompt without running the model.
    """
    if input_ids.ndim != 2 or token_mask.shape != input_ids.shape:
        raise ValueError("input_ids and token_mask must have the same shape [B, L]")
    if input_ids.device != token_mask.device:
        raise ValueError("input_ids and token_mask must be on the same device")
    if input_ids.shape[0] == 0 or not token_mask.bool().any(dim=1).all():
        raise ValueError("Each prompt must contain at least one valid token")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError("num_steps must be an integer of at least 1")
    for name, token_id in (
        ("eos_token_id", eos_token_id),
        ("pad_token_id", pad_token_id),
    ):
        if token_id is not None and (type(token_id) is not int or token_id < 0):
            raise ValueError(f"{name} must be a non-negative integer or None")

    current_ids = input_ids.clone()
    current_mask = token_mask
    finished = torch.zeros(
        input_ids.shape[0], dtype=torch.bool, device=input_ids.device
    )

    for start in tqdm(range(0, max_new_tokens, block_size), "Block"):
        block_length = min(block_size, max_new_tokens - start)
        active = ~finished
        needs_padding = eos_token_id is not None and bool(finished.any())
        if needs_padding and pad_token_id is None:
            raise ValueError(
                "pad_token_id is required when padding sequences that finish early"
            )

        if block_size == 1:
            next_ids = denoise_next_token(
                model,
                current_ids,
                current_mask,
                noise_schedule,
                num_steps=num_steps,
                sampler=sampler,
                temperature=temperature,
                kv_cache=kv_cache,
            )
            if needs_padding:
                next_ids = next_ids.masked_fill(finished[:, None], pad_token_id)
            block_mask = active[:, None].to(dtype=current_mask.dtype)
        else:
            next_ids = denoise_next_block(
                model,
                current_ids,
                current_mask,
                noise_schedule,
                block_size=block_size,
                block_length=block_length,
                active_mask=active,
                num_steps=num_steps,
                sampler=sampler,
                temperature=temperature,
                kv_cache=kv_cache,
            )
            # An inactive attention mask does not suppress the returned token IDs.
            # Discard predictions for rows that finished in an earlier block.
            if needs_padding:
                next_ids = next_ids.masked_fill(finished[:, None], pad_token_id)
            block_mask = (
                active[:, None].expand_as(next_ids).to(dtype=current_mask.dtype).clone()
            )
            if eos_token_id is not None:
                for row in range(next_ids.shape[0]):
                    if not active[row]:
                        continue
                    eos_positions = (next_ids[row] == eos_token_id).nonzero()
                    if eos_positions.numel():
                        eos_pos = eos_positions[0].item()
                        finished[row] = True
                        if eos_pos + 1 < block_length:
                            if pad_token_id is None:
                                raise ValueError(
                                    "pad_token_id is required when padding after EOS"
                                )
                            next_ids[row, eos_pos + 1 :] = pad_token_id
                            block_mask[row, eos_pos + 1 :] = 0

        if eos_token_id is not None and block_size > 1:
            more_tokens = start + block_length < max_new_tokens
            if (
                more_tokens
                and finished.any()
                and not finished.all()
                and pad_token_id is None
            ):
                raise ValueError(
                    "pad_token_id is required when padding sequences that finish early"
                )

        current_ids = torch.cat([current_ids, next_ids], dim=1)
        current_mask = torch.cat([current_mask, block_mask], dim=1)
        if eos_token_id is not None and block_size == 1:
            finished |= active & (next_ids[:, 0] == eos_token_id)
        if eos_token_id is not None and finished.all():
            break

    return current_ids
