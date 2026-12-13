# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from torch import nn
from types import SimpleNamespace


class _FakeCharTokenizer:
    """Minimal byte/char tokenizer distinguishing promoted control tokens from data tokens."""

    SPECIALS = {
        '<|im_start|>': 248045,
        '<|im_end|>': 248046,
        '<think>': 248068,
        '</think>': 248069,
        '<tool_call>': 248058,
        '</tool_call>': 248059,
    }

    def __init__(self):
        self.tokenizer = self

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.SPECIALS[tok]

    def tokenize_segment(self, text: str, allow_special: bool = False):
        if not allow_special:
            return [ord(ch) for ch in text]
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sp_id in self.SPECIALS.items():
                if text.startswith(sp, i):
                    ids.append(sp_id)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(ord(text[i]))
                i += 1
        return ids


def test_split_inline_think_handles_whitespace_and_part_lists_without_double_tags():
    from swift.template.templates.qwen4_moe import Qwen4MoeTemplate, _split_inline_think_content

    split_fns = [_split_inline_think_content]
    try:
        from swift.dev.template.families.qwen import _split_inline_think_content as split_dev
        split_fns.append(split_dev)
    except ImportError:
        pass

    for split_fn in split_fns:
        # 1) Leading whitespace before <think>
        r, ans = split_fn('\n  <think>\nstep 1\n</think>\nFinal answer')
        assert r.strip() == 'step 1'
        assert ans == 'Final answer'

        # 2) OpenAI/MLLM list-of-parts content
        orig_parts = [{'type': 'text', 'text': '\n<think>clinical reasoning</think>\nDiagnosis: A'}]
        r2, ans2 = split_fn(orig_parts)
        assert r2 == 'clinical reasoning'
        assert ans2 == [{'type': 'text', 'text': 'Diagnosis: A'}]
        # Original input dict must not be mutated in place
        assert orig_parts[0]['text'].startswith('\n<think>')

        # 3) Thought-only part followed by separate answer part
        r3, ans3 = split_fn([{'type': 'text', 'text': '<think>only thought</think>'}, {'type': 'text', 'text': 'Ans'}])
        assert r3 == 'only thought'
        assert ans3 == [{'type': 'text', 'text': 'Ans'}]

        # 4) Media before <think> is left untouched
        media_first = [{'type': 'image'}, {'type': 'text', 'text': '<think>x</think>y'}]
        r4, ans4 = split_fn(media_first)
        assert r4 is None
        assert ans4 == media_first

    # Verify Qwen4MoeTemplate._assistant_parts emits exactly one special </think> and no literal '<think>' in body
    tmpl = object.__new__(Qwen4MoeTemplate)
    tmpl.processor = _FakeCharTokenizer()
    part_msg = [{'type': 'text', 'text': '  <think>check labs</think>\nOrder CBC'}]
    for msg_content in ('\n<think>check labs</think>\nOrder CBC', part_msg):
        head, body, _ = tmpl._assistant_parts({
            'role': 'assistant',
            'content': msg_content
        },
                                              is_history=False,
                                              preserve_thinking=True,
                                              thinking_off=False)
        assert head == ['<|im_start|>assistant\n', '<think>']
        assert body[0] == [ord(c) for c in 'check labs']
        assert body[1] == '</think>'
        assert body[2] == [ord(c) for c in 'Order CBC']
        assert body[-1] == '<|im_end|>'


def test_qwen4_ple_packed_dilated_short_conv_zero_cross_document_bleed():
    from swift.model.models.qwen import _patch_qwen4_exp_ple_packed_short_conv

    mq4 = pytest.importorskip('transformers.models.qwen4_moe.modeling_qwen4_moe')
    cfg_mod = pytest.importorskip('transformers.models.qwen4_moe.configuration_qwen4_moe')

    _patch_qwen4_exp_ple_packed_short_conv()
    try:
        from swift.dev.model.loader._qwen_linear_attn_packing import patch_qwen_packed_linear_attention_and_ple
        patch_qwen_packed_linear_attention_and_ple()
    except ImportError:
        pass

    cfg = cfg_mod.Qwen4MoeTextConfig(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hc_count=4,
        ple_layer_ids=[2],
        eos_token_id=248046,
        ple_embed_dim=48,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=16,
    )
    torch.manual_seed(7)
    ple = mq4.Qwen4MoeTextPLELayer(cfg, layer_idx=1, ple_layer_index=0)
    hc_dim = cfg.hidden_size * cfg.hc_count

    seq_a = torch.randn(1, 7, hc_dim, requires_grad=True)
    seq_b = torch.randn(1, 11, hc_dim, requires_grad=True)
    seq_c = torch.randn(1, 6, hc_dim, requires_grad=True)

    # Independent per-document reference
    ref_cat = torch.cat([
        ple._short_conv(seq_a.detach(), None),
        ple._short_conv(seq_b.detach(), None),
        ple._short_conv(seq_c.detach(), None),
    ],
                        dim=1)

    packed = torch.cat([seq_a, seq_b, seq_c], dim=1)
    cu = torch.tensor([0, 7, 18, 24], dtype=torch.int32)
    out_packed = ple._short_conv(packed, None, cu_seq_lens_q=cu)
    torch.testing.assert_close(out_packed, ref_cat, rtol=1e-5, atol=1e-5)

    # Loss ONLY on document B & C must produce strictly zero gradient on document A
    out_packed[:, 7:, :].sum().backward()
    assert torch.count_nonzero(seq_a.grad).item() == 0
    assert torch.count_nonzero(seq_b.grad).item() > 0


def test_qwen4_gdn_preserves_cache_kwarg_and_packed_fla_isolation():
    from swift.model.models.qwen import (_patch_qwen3_5_linear_attention_sequence_parallel,
                                         _register_qwen3_5_vision_kwargs_hook)

    mq4 = pytest.importorskip('transformers.models.qwen4_moe.modeling_qwen4_moe')
    cfg_mod = pytest.importorskip('transformers.models.qwen4_moe.configuration_qwen4_moe')

    _patch_qwen3_5_linear_attention_sequence_parallel()

    cfg = cfg_mod.Qwen4MoeTextConfig(
        num_hidden_layers=2,
        layer_types=['linear_attention', 'linear_attention'],
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
    )
    gdn = mq4.Qwen4MoeTextGatedDeltaNet(cfg, layer_idx=0)

    # 1) Verify `cache=...` keyword argument (Qwen4Moe DecoderLayer convention) is preserved, not wiped
    cache = mq4.DynamicCache(config=cfg)
    x = torch.randn(1, 5, 64)
    _ = gdn(x, cache=cache)
    assert cache.get_recurrent_state(0, state_idx=0) is not None

    # 2) Verify vision packing kwargs pre-hook strips text packing kwargs before vision forward
    seen_kwargs = {}

    class _DummyVision(nn.Module):

        def forward(self, pixel_values, **kwargs):
            seen_kwargs.update(kwargs)
            return pixel_values

    dummy_mllm = SimpleNamespace(visual=None, model=SimpleNamespace(visual=_DummyVision()))
    _register_qwen3_5_vision_kwargs_hook(dummy_mllm)
    _ = dummy_mllm.model.visual(
        torch.ones(1, 4), cu_seq_lens_q=torch.tensor([0, 2, 4]), max_length_q=2, grid_thw='kept')
    assert 'cu_seq_lens_q' not in seen_kwargs
    assert 'max_length_q' not in seen_kwargs
    assert seen_kwargs == {'grid_thw': 'kept'}

    # 3) On CUDA with `fla`, verify packed `cu_seq_lens_q` produces zero cross-document bleed vs separate forwards
    if torch.cuda.is_available():
        pytest.importorskip('fla')
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        gdn_cuda = gdn.to(device='cuda', dtype=dt)
        xa = torch.randn(1, 32, 64, device='cuda', dtype=dt, requires_grad=True)
        xb = torch.randn(1, 48, 64, device='cuda', dtype=dt, requires_grad=True)
        with torch.no_grad():
            ya_ref = gdn_cuda(xa.detach())
            yb_ref = gdn_cuda(xb.detach())
            y_ref = torch.cat([ya_ref, yb_ref], dim=1)

        x_pack = torch.cat([xa, xb], dim=1)
        cu = torch.tensor([0, 32, 80], device='cuda', dtype=torch.int32)
        y_pack = gdn_cuda(x_pack, cu_seq_lens_q=cu)
        torch.testing.assert_close(y_pack, y_ref, rtol=2e-2, atol=2e-2)
        y_pack[:, 32:, :].sum().backward()
        assert torch.count_nonzero(xa.grad).item() == 0
        assert torch.count_nonzero(xb.grad).item() > 0
