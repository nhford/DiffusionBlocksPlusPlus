# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This code is adapted from the Hugging Face implementation of Llama 2, which can be found below.
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py

import math
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Union, Unpack
from venv import logger

import torch
import torch.nn.functional as F
from liger_kernel.transformers.fused_linear_cross_entropy import (
    LigerFusedLinearCrossEntropyLoss,
)
from torch import nn
from transformers import LlamaConfig, LlamaPreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.models.llama.modeling_llama import (
    KwargsForCausalLM,
    LlamaAttention,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

from diffusion_blocks_plus_plus.disk_offloading import map_to_file, unmap_from_file

from .noise_level_manager import NoiseLevelDistribution

DEFAULT_SCHEDULE = NoiseLevelDistribution()


class AdaRMS(nn.Module):
    """RMSNorm equivalent to the AdaLN normalization from Peebles and Xie
    (https://arxiv.org/abs/2212.09748).

    This layer takes an embedding and a conditioning tensor, whose dimensions
    must be broadcastable except for the last dimension, computes a bias and
    scale for each channel, and then applies RMSNorm on the embeddings using the
    computed bias and scale.

    Args:
        cond_size: The size of the conditioning vector
        features: The size of the embeddings being normalized by this layer.
        bias: Whether this layer applies embeddings to the normalized
        embeddings.

    Shape:
        - Input (embeddings): (batch_size, sequence, features)
        - Input (conditioning): (batch_size, 1 or sequence, cond_size)
        - Output: (batch_size, sequence, features)
    """

    def __init__(
        self, cond_size: int, features: int, eps: float, bias=True, hidden_bias=True
    ):
        super().__init__()
        self.silu = nn.SiLU()
        self.bias = bias
        self.eps = eps
        if bias:
            self.linear = nn.Linear(cond_size, features * 2, bias=hidden_bias)
        else:
            self.linear = nn.Linear(cond_size, features, bias=hidden_bias)

    def forward(self, embeddings: torch.Tensor, conditioning: torch.Tensor):
        if (
            conditioning.ndim != 3
            or conditioning.shape[0] != embeddings.shape[0]
            or conditioning.shape[1] not in (1, embeddings.shape[1])
        ):
            raise ValueError(
                "Conditioning must have shape (batch_size, 1 or sequence_length, cond_size)"
            )
        rmsnorm_params: torch.Tensor = self.silu(self.linear(conditioning))
        if self.bias:
            scale, bias = rmsnorm_params.chunk(2, -1)
        else:
            scale = rmsnorm_params
            bias = torch.zeros_like(scale)

        scale = scale + 1

        rms = ((embeddings * embeddings).mean(-1, keepdim=True) + self.eps).sqrt()

        return embeddings / rms * scale + bias


class TimestepEmbedder(nn.Module):
    """
    This module computes timestep embeddings by running a frequency embedding
    through a MLP.

    Takes log-SNR (lambda) timesteps of shape [batch_size, sequence] and returns
    embeddings of shape [batch_size, sequence, hidden_size]. Legacy
    [batch_size] inputs are treated as [batch_size, 1].
    """

    def __init__(self, hidden_size, frequency_embedding_size=256, apply_freq_fix=True):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.apply_freq_fix = apply_freq_fix

    @staticmethod
    def timestep_embedding(t, dim, max_frequency=10000, apply_freq_fix=True):
        if t.ndim == 1:
            t = t[:, None]
        # Note: We modify Sakana.ai's implementation of the code here to use a
        # large maximum frequency instead of a period.
        # This should make the timestep embedding more informative.
        half = dim // 2
        freqs = torch.exp(
            math.log(max_frequency) * torch.arange(start=0, end=half) / half
        ).to(t.device)
        if not apply_freq_fix:
            freqs = freqs.reciprocal()
        args = t[..., None] * freqs
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[..., :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(
            t,
            self.frequency_embedding_size,
            apply_freq_fix=self.apply_freq_fix,
        ).to(dtype=next(self.parameters()).dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class LlamaDiTConfig(LlamaConfig):
    # Defaults follow Appendix E.4 in the Sakana.ai paper
    cond_hidden_size: int  # hidden dimension size for both timestep embedder and adarms

    def __init__(
        self,
        vocab_size=32000,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=None,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        head_dim=None,
        cond_hidden_size: int | None = None,
        use_timestep_embedding=True,
        num_blocks=4,
        block_boundaries: list[float] | None = None,
        apply_freq_fix=True,
        timestep_conditioning="per-token",
        output_embedding_norm="rms",
        normalize_block_timesteps=True,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pretraining_tp=pretraining_tp,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            mlp_bias=mlp_bias,
            head_dim=head_dim,
            **kwargs,
        )

        if cond_hidden_size is None:
            self.cond_hidden_size = self.hidden_size // 6
        else:
            self.cond_hidden_size = cond_hidden_size

        self.use_timestep_embedding = use_timestep_embedding
        self.num_blocks = num_blocks
        if self.num_hidden_layers % self.num_blocks != 0:
            raise ValueError(
                f"The number of blocks ({self.num_blocks}) should divide the number of hidden layers ({self.num_hidden_layers})."
            )
        if block_boundaries is None:
            self.block_boundaries = DEFAULT_SCHEDULE.get_block_lambdas(self.num_blocks)
        else:
            self.block_boundaries = block_boundaries
        self.apply_freq_fix = apply_freq_fix
        self.timestep_conditioning = timestep_conditioning
        if output_embedding_norm not in ("rms", "l2"):
            raise ValueError(
                f"output_embedding_norm must be 'rms' or 'l2', got {output_embedding_norm!r}."
            )
        self.output_embedding_norm = output_embedding_norm
        # If True, the lambda fed to each block's timestep embedder is rescaled
        # to [0, 1] relative to that block's lambda range.
        self.normalize_block_timesteps = normalize_block_timesteps


class LlamaDiTDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaDiTConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)
        self.use_timestep_embedding = config.use_timestep_embedding

        self.mlp = LlamaMLP(config)
        if self.use_timestep_embedding:
            self.input_layernorm = AdaRMS(
                config.cond_hidden_size, config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = AdaRMS(
                config.cond_hidden_size, config.hidden_size, eps=config.rms_norm_eps
            )

        else:
            self.input_layernorm = LlamaRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = LlamaRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_value: Cache | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        cache_position: torch.LongTensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor]
        | None = None,  # necessary, but kept here for BC
        timestep_embeddings: torch.Tensor | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.FloatTensor, tuple[torch.FloatTensor, torch.FloatTensor] | None]:
        residual = hidden_states
        if self.use_timestep_embedding:
            hidden_states = self.input_layernorm(hidden_states, timestep_embeddings)
        else:
            hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        if self.use_timestep_embedding:
            hidden_states = self.post_attention_layernorm(
                hidden_states, timestep_embeddings
            )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs


class LlamaDiTModel(LlamaPreTrainedModel):
    def __init__(self, config: LlamaDiTConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers // config.num_blocks

        self.layers = nn.ModuleList(
            [
                LlamaDiTDecoderLayer(config, layer_idx)
                for layer_idx in range(self.num_hidden_layers)
            ]
        )
        self.use_timestep_embedding = config.use_timestep_embedding
        if self.use_timestep_embedding:
            # We add this so that large norms from noise process don't throw off our results.
            self.input_norm = AdaRMS(
                config.cond_hidden_size, config.hidden_size, eps=config.rms_norm_eps
            )
            self.norm = AdaRMS(
                config.cond_hidden_size, config.hidden_size, eps=config.rms_norm_eps
            )
            self.time_embedder = TimestepEmbedder(
                config.cond_hidden_size, apply_freq_fix=config.apply_freq_fix
            )
        else:
            # We add this so that large norms from noise process don't throw off our results.
            self.input_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        lam: torch.FloatTensor | None = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> BaseModelOutputWithPast:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if (lam is None) == self.use_timestep_embedding:
            raise ValueError(
                "You must specify lam iff use_timestep_embedding is active"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # TODO (joao): remove this exception in v4.56 -- it exists for users that try to pass a legacy cache
        if not isinstance(past_key_values, (type(None), Cache)):
            raise TypeError(
                "The `past_key_values` should be either a `Cache` object or `None`."
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask,
            inputs_embeds,
            cache_position,
            past_key_values,
            output_attentions,
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        if self.use_timestep_embedding:
            timestep_embeddings = self.time_embedder(lam)

        if self.use_timestep_embedding:
            hidden_states = self.input_norm(hidden_states, timestep_embeddings)
        else:
            hidden_states = self.input_norm(hidden_states)

        for decoder_layer in self.layers[: self.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **(
                    dict(
                        timestep_embeddings=timestep_embeddings,
                    )
                    if self.use_timestep_embedding
                    else {}
                ),
                **flash_attn_kwargs,
            )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if self.use_timestep_embedding:
            hidden_states = self.norm(hidden_states, timestep_embeddings)
        else:
            hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def _update_causal_mask(
        self,
        attention_mask: Union[torch.Tensor, "BlockMask"],
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool = False,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and (attention_mask == 0.0).any():
                return attention_mask
            return None
        if self.config._attn_implementation == "flex_attention":
            if isinstance(attention_mask, torch.Tensor):
                attention_mask = make_flex_block_causal_mask(attention_mask)
            return attention_mask

        # For SDPA, when possible, we will rely on its `is_causal` argument instead of its `attn_mask` argument, in
        # order to dispatch on Flash Attention 2. This feature is not compatible with static cache, as SDPA will fail
        # to infer the attention mask.
        past_seen_tokens = (
            past_key_values.get_seq_length() if past_key_values is not None else 0
        )
        using_compilable_cache = (
            past_key_values.is_compileable if past_key_values is not None else False
        )

        # When output attentions is True, sdpa implementation's forward method calls the eager implementation's forward
        if (
            self.config._attn_implementation == "sdpa"
            and not using_compilable_cache
            and not output_attentions
            and AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            )
        ):
            return None

        dtype = input_tensor.dtype
        sequence_length = input_tensor.shape[1]
        if using_compilable_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        # In case the provided `attention` mask is 2D, we generate a causal mask here (4D).
        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu", "npu"]
            and not output_attentions
        ):
            # Attend to all tokens in fully masked rows in the causal_mask, for example the relevant first rows when
            # using left padding. This is required by F.scaled_dot_product_attention memory-efficient attention path.
            # Details: https://github.com/pytorch/pytorch/issues/110213
            min_dtype = torch.finfo(dtype).min
            causal_mask = AttentionMaskConverter._unmask_unattended(
                causal_mask, min_dtype
            )

        return causal_mask

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        cache_position: torch.Tensor,
        batch_size: int,
        **kwargs,
    ):
        """
        Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
        `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

        Args:
            attention_mask (`torch.Tensor`):
                A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape
                `(batch_size, 1, query_length, key_value_length)`.
            sequence_length (`int`):
                The sequence length being processed.
            target_length (`int`):
                The target length: when generating with static cache, the mask should be as long as the static cache,
                to account for the 0 padding, the part of the cache that is not filled yet.
            dtype (`torch.dtype`):
                The dtype to use for the 4D attention mask.
            cache_position (`torch.Tensor`):
                Indices depicting the position of the input sequence tokens in the sequence.
            batch_size (`torch.Tensor`):
                Batch size.
        """
        if attention_mask is not None and attention_mask.dim() == 4:
            # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length),
                fill_value=min_dtype,
                dtype=dtype,
                device=cache_position.device,
            )
            if sequence_length != 1:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask *= torch.arange(
                target_length, device=cache_position.device
            ) > cache_position.reshape(-1, 1)
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = (
                    causal_mask.clone()
                )  # copy to contiguous memory for in-place edit
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[
                    :, None, None, :
                ].to(causal_mask.device)
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[
                    :, :, :, :mask_length
                ].masked_fill(padding_mask, min_dtype)

        return causal_mask


class LlamaDiTBlockForCausalLM(LlamaPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size

        self.model = LlamaDiTModel(config)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        lam: torch.FloatTensor | None = None,
        use_liger: bool = False,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            lam=lam,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        assert hidden_states is not None

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )

        logits = None
        loss = None

        if use_liger:
            if labels is None:
                raise ValueError("labels must be provided when use_liger is true.")
            kept = hidden_states[:, slice_indices, :]
            batch, kept_len, hidden_dim = kept.shape
            liger_loss = LigerFusedLinearCrossEntropyLoss(reduction="none")
            loss = liger_loss(
                self.lm_head.weight,
                kept.reshape(-1, hidden_dim),
                labels.reshape(-1),
            ).view(batch, kept_len)
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            if labels is not None:
                loss = self.loss_function(
                    logits=logits,
                    labels=labels,
                    vocab_size=self.config.vocab_size,
                    **kwargs,
                )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class LlamaDiTForCausalLM(LlamaPreTrainedModel):
    """DiffusionBlocks implementation."""

    def __init__(self, config: LlamaDiTConfig):
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.padding_idx = config.pad_token_id
        self.num_blocks = config.num_blocks
        self.rms_norm_eps = config.rms_norm_eps
        self.save_path = tempfile.TemporaryDirectory(prefix="llama_dit_for_causal_lm_")
        self.block_boundaries = [*config.block_boundaries]
        self.input_embedding = nn.Embedding(
            self.vocab_size, self.hidden_size, self.padding_idx
        )
        self.embed_timesteps = config.use_timestep_embedding
        self.timestep_conditioning = config.timestep_conditioning
        self.output_embedding_norm = config.output_embedding_norm
        self.normalize_block_timesteps = config.normalize_block_timesteps

        self.blocks = nn.ModuleList()
        for block_idx in range(self.num_blocks):
            block = LlamaDiTBlockForCausalLM(config)
            map_to_file(block, Path(self.save_path.name) / f"block_{block_idx}")
            self.blocks.append(block)

        self.is_mapped = [True] * self.num_blocks
        self._disable_offloading = False
        self.primary_device = torch.device("cpu")

        self.post_init()

    @property
    def disable_offloading(self) -> bool:
        return self._disable_offloading

    @disable_offloading.setter
    def disable_offloading(self, value: bool):
        """Disabling offloading unmaps every block: all weights become
        ordinary in-memory tensors on the primary device."""
        self._disable_offloading = value
        if not value:
            return
        for block_idx, block in enumerate(self.blocks):
            assert isinstance(block, PreTrainedModel)
            if self.is_mapped[block_idx]:
                unmap_from_file(block)
                self.is_mapped[block_idx] = False
            block.to(self.primary_device)

    def block_parameters(self, block_idx: int, include_embedding: bool):
        """Get the trainable parameters for a particular block.

        Args:
            block_idx: The index of the block thats is being trained.
            include_embedding: Whether to include the parameters for the input
                embedding. This should be False if the embedding is frozen.
        """
        if not 0 <= block_idx < self.num_blocks:
            raise ValueError(f"Invalid block index: {block_idx=}, {self.num_blocks=}")

        if include_embedding:
            yield from self.input_embedding.parameters()
        yield from self.blocks[block_idx].parameters()

    def set_primary_device(self, device: torch.device):
        self.primary_device = device
        for block_idx in range(self.num_blocks):
            if not self.is_mapped[block_idx]:
                self.blocks[block_idx].to(device)
        self.input_embedding.to(device)

    def set_loaded_block(self, block_idx: int):
        if not 0 <= block_idx < self.num_blocks:
            raise ValueError(f"Invalid block index: {block_idx=}, {self.num_blocks=}")
        if self.disable_offloading:
            return

        for mapping_block_idx, block in enumerate(self.blocks):
            if mapping_block_idx == block_idx:
                continue
            if self.is_mapped[mapping_block_idx]:
                continue

            assert isinstance(block, LlamaDiTBlockForCausalLM)
            map_to_file(block, Path(self.save_path.name) / f"block_{mapping_block_idx}")
            self.is_mapped[mapping_block_idx] = True

        self.blocks[block_idx].to(self.primary_device)
        self.is_mapped[block_idx] = False

    def _normalize_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.output_embedding_norm == "l2":
            return F.normalize(embeddings, p=2, dim=-1)
        return F.rms_norm(
            embeddings,
            normalized_shape=(self.hidden_size,),
            eps=self.rms_norm_eps,
        )

    def embed_input_ids(self, input_ids: torch.Tensor):
        return self._normalize_embeddings(self.input_embedding(input_ids))

    def embed_output_logits(self, logits: torch.Tensor):
        assert logits.shape[-1] == self.vocab_size
        likelihoods = F.softmax(logits, dim=-1)
        embeddings = self._normalize_embeddings(self.input_embedding.weight)
        return likelihoods @ embeddings

    def normalize_lambda_within_block(
        self, lam: torch.Tensor, block_idx: int
    ) -> torch.Tensor:
        """Rescale lambda to [0, 1] within the block's lambda range. Clean
        positions (lambda == 0, used by per-token conditioning) stay at 0."""
        lower = self.block_boundaries[block_idx]
        upper = self.block_boundaries[block_idx + 1]
        normalized = ((lam - lower) / (upper - lower)).clamp(0.0, 1.0)
        return torch.where(lam == 0, torch.zeros_like(lam), normalized)

    def get_block_from_lambda(self, lam: float | torch.Tensor) -> int:
        """Select by log-SNR (lambda = -log sigma); exact boundaries use the
        lower-noise block."""
        if isinstance(lam, torch.Tensor):
            lam = lam.float()
            clean_positions = lam == 0
            noisy_positions = ~clean_positions
            if clean_positions.all():
                minimum_lam = maximum_lam = 0
            else:
                minimum_lam = lam.where(noisy_positions, float("infinity")).min()
                minimum_lam = minimum_lam.item()
                maximum_lam = lam.where(noisy_positions, float("-infinity")).max()
                maximum_lam = maximum_lam.item()
        else:
            minimum_lam = maximum_lam = lam

        extended_lam_boundaries = [
            float("-infinity"),
            *self.block_boundaries[1:-1],
            float("infinity"),
        ]

        matching_blocks = [
            block_idx
            for block_idx, (lower_bound, upper_bound) in enumerate(
                pairwise(extended_lam_boundaries)
            )
            if minimum_lam >= lower_bound and maximum_lam <= upper_bound
        ]
        if len(matching_blocks) == 0:
            raise ValueError(
                f"No matching blocks! {minimum_lam=}, {maximum_lam=}, {extended_lam_boundaries=}"
            )
        return matching_blocks[0]

    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        lam: torch.Tensor | None = None,
        block_idx: int | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        use_cache: bool | None = None,
        use_liger: bool = False,
        labels: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: torch.LongTensor | None = None,
    ):
        if lam is None and self.embed_timesteps:
            raise ValueError("Must specify lam when embed_timesteps is true")

        if block_idx is None:
            if lam is None:
                raise ValueError("Must specify lam or block_idx")
            block_idx = self.get_block_from_lambda(lam)

        if not 0 <= block_idx < self.num_blocks:
            raise ValueError(f"Invalid block index: {block_idx=}, {self.num_blocks=}")

        self.set_loaded_block(block_idx)

        target_block = self.blocks[block_idx]

        if self.embed_timesteps and self.normalize_block_timesteps:
            lam = self.normalize_lambda_within_block(lam, block_idx)
        timestep_embedding = {"lam": lam} if self.embed_timesteps else {}

        return target_block(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            logits_to_keep=logits_to_keep,
            use_cache=use_cache,
            use_liger=use_liger,
            labels=labels,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **timestep_embedding,
        )
