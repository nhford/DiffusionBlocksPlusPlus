import torch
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
):
    """Predict clean token logits from constant-variance noisy embeddings."""
    model.set_primary_device(device)
    model.eval()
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
        attention_mask=attention_mask,
        position_ids=position_ids,
        lam=lambdas,
        block_idx=block_idx,
        logits_to_keep=noisy_embeddings.shape[1],
        use_cache=False,
    )
    logits = outputs.logits
    assert logits is not None
    return logits


@torch.no_grad()
def denoise_next_token(
    model,
    input_ids: torch.Tensor,
    token_mask: torch.Tensor,
    noise_schedule,
    *,
    num_steps: int = 10,
    sampler: str = "karras_euler",
) -> torch.Tensor:
    """Denoise one next token per prompt and return greedy IDs with shape [B, 1].

    input_ids and token_mask describe only the known prompt, with shape [B, L].
    Each prompt must contain a valid token (use BOS for an empty text prompt).
    num_steps counts log-SNR levels, followed by a final logit prediction.
    sampler uses the same Karras and DPM++ solvers as model evaluation.
    This is single-token autoregressive decoding (BD3-LM block size 1).
    All input tensors must be on the same device.
    """
    if input_ids.ndim != 2 or token_mask.shape != input_ids.shape:
        raise ValueError("input_ids and token_mask must have the same shape [B, L]")
    if input_ids.device != token_mask.device:
        raise ValueError("input_ids and token_mask must be on the same device")
    if input_ids.shape[0] == 0 or not token_mask.bool().any(dim=1).all():
        raise ValueError("Each prompt must contain at least one valid token")
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError("num_steps must be an integer of at least 1")

    device = input_ids.device
    model.set_primary_device(device)
    model.eval()
    clean_embeddings = model.embed_input_ids(input_ids)
    batch_size = input_ids.shape[0]

    # The mask helper expects the clean prompt followed by one valid noisy slot.
    combined_mask = torch.cat([token_mask, token_mask.new_ones((batch_size, 1))], dim=1)
    position_ids = mask_to_pos(combined_mask)
    attention_mask = build_decoding_attention_mask(combined_mask).to(
        dtype=clean_embeddings.dtype
    )

    # Training and evaluation now use unit-variance inputs, with lambda
    # increasing from high noise to low noise. The sampler handles scaling.
    lambdas = noise_schedule.get_discrete_lambdas(num_steps)
    noisy_embeddings = torch.randn_like(clean_embeddings[:, :1, :])

    def get_logits(noisy: torch.Tensor, lam: float) -> torch.Tensor:
        return predict_noisy_logits(
            model,
            clean_embeddings,
            noisy,
            attention_mask,
            position_ids,
            lam,
            device,
        )

    def data_prediction(noisy: torch.Tensor, lam: float) -> torch.Tensor:
        return model.embed_output_logits(get_logits(noisy, lam))

    noisy_embeddings = sample(
        noisy_embeddings, lambdas, data_prediction, sampler=sampler
    )
    return get_logits(noisy_embeddings, lambdas[-1]).argmax(dim=-1)


@torch.no_grad()
def generate(
    model,
    input_ids: torch.Tensor,
    token_mask: torch.Tensor,
    noise_schedule,
    *,
    max_new_tokens: int,
    num_steps: int = 10,
    sampler: str = "karras_euler",
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> torch.Tensor:
    """Generate a continuation by repeatedly denoising one next token.

    input_ids and token_mask describe the known prompt with shape [B, L].
    Each row needs a valid token; use BOS for an empty text prompt.
    max_new_tokens limits continuation length; num_steps counts log-SNR levels
    per generated token. sampler selects a shared Karras or DPM++ solver.
    Inputs are not modified. Generation denoises one token at a time.

    If eos_token_id is provided, stop each row at its first generated EOS.
    pad_token_id is required if a row finishes before the rest of the batch
    and more tokens are generated. It may equal eos_token_id.

    Return prompt plus continuation IDs with shape [B, L + steps_taken],
    including original prompt padding and padding for rows that finish early.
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

    for _ in range(max_new_tokens):
        active = ~finished
        needs_padding = eos_token_id is not None and bool(finished.any())
        if needs_padding and pad_token_id is None:
            raise ValueError(
                "pad_token_id is required when padding sequences that finish early"
            )

        # Pass only known context; the helper adds its own noisy slot and
        # rebuilds positions and attention for the growing sequence.
        next_ids = denoise_next_token(
            model,
            current_ids,
            current_mask,
            noise_schedule,
            num_steps=num_steps,
            sampler=sampler,
        )
        if needs_padding:
            next_ids = next_ids.masked_fill(finished[:, None], pad_token_id)

        current_ids = torch.cat([current_ids, next_ids], dim=1)
        # A newly generated EOS is valid. Only padding added on later steps
        # is masked out, even when pad_token_id and eos_token_id are equal.
        current_mask = torch.cat(
            [current_mask, active[:, None].to(dtype=current_mask.dtype)], dim=1
        )
        if eos_token_id is not None:
            finished |= active & (next_ids[:, 0] == eos_token_id)
            if finished.all():
                break

    return current_ids
