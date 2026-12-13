# Copyright (c) ModelScope Contributors. All rights reserved.
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
from importlib import import_module
from typing import Optional

_FLA_CAUSAL_CONV1D = None
_FLA_CHUNK_GATED_DELTA_RULE = None
_TEXT_PACKING_KWARGS = ('cu_seq_lens_q', 'cu_seq_lens_k', 'max_length_q', 'max_length_k')


def _has_multiple_sequences(cu_seqlens) -> bool:
    if cu_seqlens is None:
        return False
    if torch.is_tensor(cu_seqlens):
        return cu_seqlens.numel() > 2
    try:
        return len(cu_seqlens) > 2
    except TypeError:
        return False


def _get_fla_packing_kernels():
    global _FLA_CAUSAL_CONV1D, _FLA_CHUNK_GATED_DELTA_RULE
    if _FLA_CAUSAL_CONV1D is None:
        try:
            try:
                from fla.modules.causal_conv1d import causal_conv1d as _conv1d
            except ImportError:
                from fla.modules.convolution import causal_conv1d as _conv1d
            _FLA_CAUSAL_CONV1D = _conv1d
        except Exception:
            pass
    if _FLA_CHUNK_GATED_DELTA_RULE is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _chunk_gdr
            _FLA_CHUNK_GATED_DELTA_RULE = _chunk_gdr
        except Exception:
            pass
    if _FLA_CAUSAL_CONV1D is None or _FLA_CHUNK_GATED_DELTA_RULE is None:
        raise ImportError(
            'Qwen3.5/Qwen4 linear attention packing/padding-free with multiple sequences requires '
            'flash-linear-attention (`fla`); the torch fallback does not isolate packed sequence boundaries. '
            'Install: https://github.com/fla-org/flash-linear-attention#installation')
    return _FLA_CAUSAL_CONV1D, _FLA_CHUNK_GATED_DELTA_RULE


def _run_packed_dilated_causal_conv1d(
    x_btc: torch.Tensor,
    weight_ck: torch.Tensor,
    bias: Optional[torch.Tensor],
    dilation: int,
    cu_seqlens: torch.Tensor,
    activation: Optional[str] = 'silu',
) -> torch.Tensor:
    """Vectorized zero-bleed dilated causal depthwise conv1d across packed `cu_seqlens` segments."""
    seq_len = x_btc.shape[1]
    kernel_size = weight_ck.shape[-1]
    cu = cu_seqlens.to(device=x_btc.device, dtype=torch.long)
    tok_pos = torch.arange(seq_len, device=x_btc.device, dtype=torch.long)
    seg_id = torch.searchsorted(cu[1:], tok_pos, right=True)
    seg_start = cu.index_select(0, seg_id)

    compute_dt = weight_ck.dtype
    x_w = x_btc.to(compute_dt)
    acc = torch.zeros_like(x_w)
    for j in range(kernel_size):
        shift = (kernel_size - 1 - j) * dilation
        src_pos = (tok_pos - shift).clamp_min(0)
        valid = ((tok_pos - shift) >= seg_start).to(compute_dt).view(1, seq_len, 1)
        acc = acc + (x_w.index_select(1, src_pos) * valid) * weight_ck[:, j].view(1, 1, -1)
    if bias is not None:
        acc = acc + bias.to(compute_dt).view(1, 1, -1)
    if activation in ('silu', 'swish'):
        acc = F.silu(acc)
    elif activation is not None:
        from transformers.activations import ACT2FN
        acc = ACT2FN[activation](acc)
    return acc.to(x_btc.dtype)


def _strip_text_packing_kwargs(_module, args, kwargs):
    if not any(key in kwargs for key in _TEXT_PACKING_KWARGS):
        return None
    cleaned = dict(kwargs)
    for key in _TEXT_PACKING_KWARGS:
        cleaned.pop(key, None)
    return args, cleaned


def register_qwen_vision_packing_kwargs_hook(model: nn.Module) -> None:
    """Prevent text packing `cu_seq_lens_q/k` kwargs from leaking into the vision tower."""
    visual = getattr(model, 'visual', None)
    if visual is None:
        visual = getattr(getattr(model, 'model', None), 'visual', None)
    if visual is None or getattr(visual, '_swift_text_packing_kwargs_hooked', False):
        return
    visual.register_forward_pre_hook(_strip_text_packing_kwargs, with_kwargs=True)
    visual._swift_text_packing_kwargs_hooked = True


def patch_qwen_packed_linear_attention_and_ple() -> None:
    """Wire `fla` kernels for packed `GatedDeltaNet` and isolate packed `PLE._short_conv` boundaries."""
    gdn_specs = (
        ('transformers.models.qwen3_5.modeling_qwen3_5', 'Qwen3_5GatedDeltaNet'),
        ('transformers.models.qwen3_5_moe.modeling_qwen3_5_moe', 'Qwen3_5MoeGatedDeltaNet'),
        ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextGatedDeltaNet'),
        ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextGatedDeltaNet'),
    )
    for module_name, class_name in gdn_specs:
        try:
            modeling_mod = import_module(module_name)
            gdn_cls = getattr(modeling_mod, class_name)
            apply_mask_fn = getattr(modeling_mod, 'apply_mask_to_padding_states')
        except (ImportError, AttributeError):
            continue
        if getattr(gdn_cls, '_swift_dev_packed_gdn_patched', False):
            continue

        orig_forward = gdn_cls.forward
        params = inspect.signature(orig_forward).parameters

        def _packed_gdn_forward(
            mod,
            hidden_states: torch.Tensor,
            cache_params=None,
            cache_position=None,
            attention_mask: Optional[torch.Tensor] = None,
            _orig=orig_forward,
            _params=params,
            _apply_mask=apply_mask_fn,
            **kwargs,
        ):
            effective_cache = kwargs.pop('cache', None) if cache_params is None else cache_params
            cu_seqlens = kwargs.get('cu_seq_lens_q')
            if not _has_multiple_sequences(cu_seqlens):
                fwd_kwargs = dict(kwargs)
                if 'cache_position' in _params and cache_position is not None:
                    fwd_kwargs['cache_position'] = cache_position
                if 'cache' in _params:
                    return _orig(mod, hidden_states, cache=effective_cache, attention_mask=attention_mask, **fwd_kwargs)
                return _orig(
                    mod, hidden_states, cache_params=effective_cache, attention_mask=attention_mask, **fwd_kwargs)

            fla_conv1d, fla_chunk_gdr = _get_fla_packing_kernels()
            hidden_states = _apply_mask(hidden_states, attention_mask)
            batch_size, seq_len, _ = hidden_states.shape
            if batch_size != 1:
                raise ValueError(
                    f'Packed linear attention expects batch_size == 1 with cu_seq_lens_q, got {batch_size}.')

            mixed_qkv = mod.in_proj_qkv(hidden_states)
            z = mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim)
            b = mod.in_proj_b(hidden_states).reshape(batch_size, seq_len, mod.num_v_heads)
            a = mod.in_proj_a(hidden_states).reshape(batch_size, seq_len, mod.num_v_heads)

            conv_weight = mod.conv1d.weight.squeeze(1)
            conv_bias = getattr(mod.conv1d, 'bias', None)
            conv_res = fla_conv1d(
                x=mixed_qkv,
                weight=conv_weight,
                bias=conv_bias,
                activation=mod.activation,
                cu_seqlens=cu_seqlens,
            )
            mixed_qkv = conv_res[0] if isinstance(conv_res, tuple) else conv_res
            if mixed_qkv.dim() == 2:
                mixed_qkv = mixed_qkv.unsqueeze(0)

            query, key, value = torch.split(mixed_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
            query = query.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim)
            key = key.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim)
            value = value.reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim)

            beta = b.sigmoid()
            g = -mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias)
            if mod.num_v_heads // mod.num_k_heads > 1:
                repeat = mod.num_v_heads // mod.num_k_heads
                query = query.repeat_interleave(repeat, dim=2)
                key = key.repeat_interleave(repeat, dim=2)

            core_attn_out, last_state = fla_chunk_gdr(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=effective_cache is not None,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )
            if effective_cache is not None:
                if hasattr(effective_cache, 'update_recurrent_state'):
                    effective_cache.update_recurrent_state(last_state, mod.layer_idx)
                elif hasattr(effective_cache, 'recurrent_states'):
                    effective_cache.recurrent_states[mod.layer_idx] = last_state

            core_attn_out = mod.norm(core_attn_out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, mod.value_dim)
            return mod.out_proj(core_attn_out)

        gdn_cls.forward = _packed_gdn_forward
        gdn_cls._swift_dev_packed_gdn_patched = True

    ple_specs = (
        ('transformers.models.qwen4_exp.modeling_qwen4_exp', 'Qwen4ExpTextPLELayer'),
        ('transformers.models.qwen4_moe.modeling_qwen4_moe', 'Qwen4MoeTextPLELayer'),
    )
    for module_name, class_name in ple_specs:
        try:
            modeling_mod = import_module(module_name)
            ple_cls = getattr(modeling_mod, class_name)
        except (ImportError, AttributeError):
            continue
        if getattr(ple_cls, '_swift_packed_short_conv_patched', False):
            continue

        orig_short_conv = ple_cls._short_conv

        def _packed_short_conv(self, hidden_states: torch.Tensor, cache=None, _orig=orig_short_conv, **kwargs):
            cu_seqlens = kwargs.get('cu_seq_lens_q')
            if cache is None and hidden_states.shape[0] == 1 and _has_multiple_sequences(cu_seqlens):
                return _run_packed_dilated_causal_conv1d(
                    hidden_states,
                    self.conv1d.weight.squeeze(1),
                    self.conv1d.bias,
                    self.conv1d.dilation[0],
                    cu_seqlens,
                    activation='silu',
                )
            return _orig(self, hidden_states, cache, **kwargs)

        ple_cls._short_conv = _packed_short_conv
        ple_cls._swift_packed_short_conv_patched = True
