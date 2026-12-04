import torch
import time
import argparse
import importlib
import types
import torch_npu
import torch.nn.functional as F
import torchair

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache
from torchair.configs.compiler_config import CompilerConfig

import json
import os
from typing import Dict, Optional



def _explicit_npu_linear_2d(
    linear: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Present a 2-D linear through the explicit NPU entry point when available."""
    weight = linear.weight
    bias = getattr(linear, "bias", None)
    if (
        hasattr(torch_npu, "npu_linear")
        and hidden_states.device.type == "npu"
        and hidden_states.ndim == 2
        and hidden_states.dtype in {torch.float16, torch.bfloat16, torch.float32}
        and weight.dtype == hidden_states.dtype
        and (bias is None or bias.dtype == hidden_states.dtype)
    ):
        return torch_npu.npu_linear(hidden_states, weight, bias)
    return F.linear(hidden_states, weight, bias)




class NpuFusedRMSNorm(torch.nn.Module):
    """Drop-in RMSNorm wrapper using torch_npu.npu_rms_norm.

    The torch_npu API returns (y, rstd); only y is needed for inference.
    Only the normalized output is needed for inference.
    """
    def __init__(self, old_norm: torch.nn.Module):
        super().__init__()
        self.weight = old_norm.weight
        self.variance_epsilon = float(
            getattr(old_norm, "variance_epsilon", getattr(old_norm, "eps", 1e-6))
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        if weight.dtype != hidden_states.dtype:
            weight = weight.to(dtype=hidden_states.dtype)
        out = torch_npu.npu_rms_norm(hidden_states, weight, self.variance_epsilon)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


class NpuFusedQwen3MLP(torch.nn.Module):
    """Qwen3 MLP wrapper using one gate+up projection plus torch_npu.npu_swiglu.

    Qwen3 normally computes:
        down_proj(silu(gate_proj(x)) * up_proj(x))

    npu_swiglu expects the gate/up activations concatenated along dim, so this
    wrapper combines gate_proj and up_proj into one larger Linear and then calls
    the fused SwiGLU op. It is intended for inference/eval.
    """
    def __init__(self, old_mlp: torch.nn.Module):
        super().__init__()
        gate_proj = old_mlp.gate_proj
        up_proj = old_mlp.up_proj
        down_proj = old_mlp.down_proj

        if gate_proj.in_features != up_proj.in_features:
            raise ValueError("gate_proj/up_proj input sizes differ; cannot fuse Qwen3 MLP.")
        if gate_proj.out_features != up_proj.out_features:
            raise ValueError("gate_proj/up_proj output sizes differ; cannot fuse Qwen3 MLP.")

        use_bias = (gate_proj.bias is not None) or (up_proj.bias is not None)
        device = gate_proj.weight.device
        dtype = gate_proj.weight.dtype

        self.gate_up_proj = torch.nn.Linear(
            gate_proj.in_features,
            gate_proj.out_features + up_proj.out_features,
            bias=use_bias,
            device=device,
            dtype=dtype,
        )
        self.down_proj = down_proj

        with torch.no_grad():
            self.gate_up_proj.weight.copy_(torch.cat([gate_proj.weight, up_proj.weight], dim=0))
            if use_bias:
                if gate_proj.bias is None:
                    gate_bias = torch.zeros(gate_proj.out_features, dtype=dtype, device=device)
                else:
                    gate_bias = gate_proj.bias
                if up_proj.bias is None:
                    up_bias = torch.zeros(up_proj.out_features, dtype=dtype, device=device)
                else:
                    up_bias = up_proj.bias
                self.gate_up_proj.bias.copy_(torch.cat([gate_bias, up_bias], dim=0))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(hidden_states)
        try:
            hidden_states = torch_npu.npu_swiglu(gate_up, -1)
        except TypeError:
            hidden_states = torch_npu.npu_swiglu(gate_up, dim=-1)
        if isinstance(hidden_states, (tuple, list)):
            hidden_states = hidden_states[0]
        return self.down_proj(hidden_states)


class PackedQKVProjection(torch.nn.Module):
    """One frozen projection containing Q, K, and V output rows.

    Packing happens once, before TorchAir compilation.  The forward path has
    one F.linear followed by view-only slices; it never concatenates weights
    or activations at runtime.
    """

    def __init__(
        self,
        q_proj: torch.nn.Linear,
        k_proj: torch.nn.Linear,
        v_proj: torch.nn.Linear,
    ):
        super().__init__()
        projections = (q_proj, k_proj, v_proj)
        if not all(isinstance(proj, torch.nn.Linear) for proj in projections):
            raise TypeError("Packed QKV requires three torch.nn.Linear projections.")
        if len({proj.in_features for proj in projections}) != 1:
            raise ValueError("Q/K/V projection input sizes differ; cannot pack them.")
        if len({proj.weight.device for proj in projections}) != 1:
            raise ValueError("Q/K/V projection weights are on different devices.")
        if len({proj.weight.dtype for proj in projections}) != 1:
            raise ValueError("Q/K/V projection weight dtypes differ.")
        if q_proj.weight.dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError(
                "PackedQKVProjection requires FP16 or BF16 weights; "
                f"got {q_proj.weight.dtype}."
            )

        self.in_features = q_proj.in_features
        self.q_out_features = q_proj.out_features
        self.k_out_features = k_proj.out_features
        self.v_out_features = v_proj.out_features
        self.out_features = (
            self.q_out_features + self.k_out_features + self.v_out_features
        )

        packed_weight = torch.cat(
            (q_proj.weight.detach(), k_proj.weight.detach(), v_proj.weight.detach()),
            dim=0,
        ).contiguous()
        self.weight = torch.nn.Parameter(packed_weight, requires_grad=False)

        use_bias = any(proj.bias is not None for proj in projections)
        if use_bias:
            bias_parts = []
            for proj in projections:
                if proj.bias is None:
                    bias_parts.append(
                        torch.zeros(
                            proj.out_features,
                            device=proj.weight.device,
                            dtype=proj.weight.dtype,
                        )
                    )
                else:
                    bias_parts.append(proj.bias.detach())
            packed_bias = torch.cat(tuple(bias_parts), dim=0).contiguous()
            self.bias = torch.nn.Parameter(packed_bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor):
        # Present a 2-D [tokens, hidden] input so Ascend selects MatMulV2.
        leading_shape = hidden_states.shape[:-1]
        flat_hidden = hidden_states.reshape(-1, self.in_features).contiguous()
        qkv = _explicit_npu_linear_2d(self, flat_hidden)
        qkv = qkv.reshape(*leading_shape, self.out_features)
        q_end = self.q_out_features
        k_end = q_end + self.k_out_features
        # Slices are deliberately used instead of torch.split so TorchAir can
        # keep them as views of the single packed MatMul result.
        return qkv[..., :q_end], qkv[..., q_end:k_end], qkv[..., k_end:]


def _separate_qkv_combined_rope_decode_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings,
    attention_mask: Optional[torch.Tensor],
    past_key_values=None,
    **kwargs,
):
    """Decode with separate Q/K/V projections and one combined Q/K RoPE.

    This deliberately changes only the rotary boundary.  Q/K/V remain three
    independent checkpoint-native projections, the cache remains BNSD, and
    attention still dispatches through the already-patched FIA interface.
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # Normalize in BSND so Q and K can enter
    # ApplyRotaryPosEmb together without a pre-RoPE BNSD transpose.
    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
    value_states = self.v_proj(hidden_states).view(hidden_shape)

    cos, sin = position_embeddings
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    query_states, key_states = torch_npu.npu_apply_rotary_pos_emb(
        query_states,
        key_states,
        cos,
        sin,
    )

    # ScatterUpdate performs the in-place append to the BNSD cache.
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(
            key_states,
            value_states,
            self.layer_idx,
        )

    attention_registry = self._treeattention_decode_attention_registry
    attention_impl = self.config._attn_implementation
    get_interface = getattr(attention_registry, "get_interface", None)
    if callable(get_interface):
        attention_interface = get_interface(
            attention_impl,
            self._treeattention_decode_eager_attention_forward,
        )
    else:
        attention_interface = self._treeattention_decode_eager_attention_forward
        if attention_impl != "eager":
            attention_interface = attention_registry[attention_impl]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def patch_model_for_separate_qkv_combined_rope_decode(
    model: torch.nn.Module,
) -> Dict[str, int]:
    """Replace only Qwen3 decode RoPE with one ApplyRotaryPosEmb call."""
    available = int(hasattr(torch_npu, "npu_apply_rotary_pos_emb"))
    stats = {
        "decode_combined_qk_rope_available": available,
        "decode_combined_qk_rope_modules_patched": 0,
        "decode_combined_qk_rope_modules_skipped": 0,
    }
    if not available:
        raise RuntimeError(
            "Combined Q/K decode RoPE was requested, but "
            "torch_npu.npu_apply_rotary_pos_emb is unavailable."
        )

    try:
        qwen3_modeling = importlib.import_module(
            "transformers.models.qwen3.modeling_qwen3"
        )
    except ImportError as exc:
        raise RuntimeError("Could not import Transformers Qwen3 attention.") from exc

    attention_registry = getattr(qwen3_modeling, "ALL_ATTENTION_FUNCTIONS", None)
    eager_attention_forward = getattr(
        qwen3_modeling,
        "eager_attention_forward",
        None,
    )
    if attention_registry is None or eager_attention_forward is None:
        raise RuntimeError(
            "Could not resolve the Qwen3 attention registry required by the "
            "combined-Q/K decode RoPE path."
        )

    for module in list(model.modules()):
        if "qwen3attention" not in module.__class__.__name__.lower():
            continue
        if getattr(module, "_treeattention_decode_combined_qk_rope", False):
            continue
        required = (
            "q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj",
            "head_dim", "config", "layer_idx",
        )
        if not all(hasattr(module, name) for name in required):
            stats["decode_combined_qk_rope_modules_skipped"] += 1
            continue
        if int(module.head_dim) not in {64, 128}:
            raise ValueError(
                "npu_apply_rotary_pos_emb on Atlas A2/A3 requires head_dim "
                f"64 or 128; layer {module.layer_idx} has {module.head_dim}."
            )

        module._treeattention_decode_original_attention_forward = module.forward
        module._treeattention_decode_attention_registry = attention_registry
        module._treeattention_decode_eager_attention_forward = eager_attention_forward
        module._treeattention_decode_combined_qk_rope = True
        module.forward = types.MethodType(
            _separate_qkv_combined_rope_decode_attention_forward,
            module,
        )
        stats["decode_combined_qk_rope_modules_patched"] += 1

    if stats["decode_combined_qk_rope_modules_patched"] == 0:
        raise RuntimeError("No Qwen3Attention modules were patched for decode RoPE.")

    print(
        "[Decode RoPE] Separate Q/K/V projections + combined Q/K "
        "ApplyRotaryPosEmb enabled: "
        f"patched={stats['decode_combined_qk_rope_modules_patched']} "
        f"skipped={stats['decode_combined_qk_rope_modules_skipped']}"
    )
    return stats


def install_packed_prefill_qkv(model: torch.nn.Module) -> Dict[str, int]:
    """Install one packed QKV projection per Qwen3 attention layer."""
    if not hasattr(torch_npu, "npu_apply_rotary_pos_emb"):
        raise RuntimeError("torch_npu.npu_apply_rotary_pos_emb is unavailable.")
    if not hasattr(torch_npu, "npu_fused_infer_attention_score"):
        raise RuntimeError("torch_npu.npu_fused_infer_attention_score is unavailable.")

    stats = {
        "packed_qkv_attention_modules": 0,
        "prefill_qk_rms_norm_available": int(hasattr(torch_npu, "npu_rms_norm")),
    }
    for module in model.modules():
        if "qwen3attention" not in module.__class__.__name__.lower():
            continue
        required = ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj")
        if not all(hasattr(module, name) for name in required):
            continue
        if int(getattr(module, "head_dim", 0)) not in {64, 128}:
            raise ValueError(
                "npu_apply_rotary_pos_emb requires head_dim 64 or 128; "
                f"layer {getattr(module, 'layer_idx', '?')} has {module.head_dim}."
            )
        module.qkv_proj = PackedQKVProjection(
            module.q_proj,
            module.k_proj,
            module.v_proj,
        )
        stats["packed_qkv_attention_modules"] += 1

    if stats["packed_qkv_attention_modules"] == 0:
        raise RuntimeError("No Qwen3Attention modules were found.")
    print(
        "[NPU Fusion] Installed packed prefill QKV projections: "
        f"{stats['packed_qkv_attention_modules']}"
    )
    return stats


def _resolve_model_torch_dtype(dtype_name: Optional[str]):
    """Map CLI dtype strings to from_pretrained(torch_dtype=...)."""
    name = str(dtype_name or "auto").lower().strip()
    if name in {"auto", "none", ""}:
        return "auto"
    if name in {"half", "float16", "fp16"}:
        return torch.float16
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if name in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported model dtype: {dtype_name!r}")


def install_npu_norm_and_mlp_fusions(model: torch.nn.Module) -> Dict[str, int]:
    """Install fused residual RMSNorm and packed SwiGLU modules."""
    if not hasattr(torch_npu, "npu_rms_norm"):
        raise RuntimeError("torch_npu.npu_rms_norm is unavailable.")
    if not hasattr(torch_npu, "npu_swiglu"):
        raise RuntimeError("torch_npu.npu_swiglu is unavailable.")

    stats = {"rms_norm_replaced": 0, "swiglu_mlp_replaced": 0}

    def replace_rms_norm(module_path: str) -> bool:
        leaf = module_path.split(".")[-1]
        if leaf in {"q_norm", "k_norm", "v_norm"}:
            return False
        if ".self_attn." in module_path or ".attention." in module_path:
            return False
        return leaf in {
            "input_layernorm",
            "post_attention_layernorm",
            "norm",
            "layer_norm",
        }

    def visit(parent: torch.nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            child_path = f"{prefix}.{name}" if prefix else name
            if all(
                hasattr(child, attr)
                for attr in ("gate_proj", "up_proj", "down_proj")
            ):
                setattr(parent, name, NpuFusedQwen3MLP(child))
                stats["swiglu_mlp_replaced"] += 1
                continue
            if (
                "rmsnorm" in child.__class__.__name__.lower()
                and hasattr(child, "weight")
                and replace_rms_norm(child_path)
            ):
                setattr(parent, name, NpuFusedRMSNorm(child))
                stats["rms_norm_replaced"] += 1
                continue
            visit(child, child_path)

    visit(model)
    print(
        "[NPU Fusion] Installed fused modules: "
        f"RMSNorm={stats['rms_norm_replaced']} "
        f"SwiGLU-MLP={stats['swiglu_mlp_replaced']}"
    )
    return stats


def _make_npu_fused_infer_attention_forward(
    original_attention_forward,
    mask_mode: str = "masked_true",
    scale_kw: str = "scale",
    api_version: str = "v2",
    output_layout: str = "bsnd",
    inner_precise: int = 0,
):
    """Create an ALL_ATTENTION_FUNCTIONS-compatible Ascend infer-attention wrapper.

    Uses npu_fused_infer_attention_score_v2 when available and requests BSND
    output directly to avoid a post-attention transpose.
    """
    mask_mode = (mask_mode or "masked_true").lower().strip()
    scale_kw = (scale_kw or "scale").lower().strip()
    api_version = (api_version or "v2").lower().strip()
    output_layout = (output_layout or "bsnd").lower().strip()
    inner_precise = int(inner_precise)

    def npu_fused_infer_attention_forward(
        module,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0,
        scaling=None,
        sliding_window=None,
        **kwargs,
    ):
        if (
            getattr(query_states, "device", None) is None
            or query_states.device.type != "npu"
            or (dropout is not None and float(dropout) != 0.0)
            or sliding_window is not None
        ):
            return original_attention_forward(
                module,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                sliding_window=sliding_window,
                **kwargs,
            )

        scale_value = float(scaling if scaling is not None else getattr(module, "scaling", 1.0))
        q = query_states.contiguous()
        k = key_states.contiguous()
        v = value_states.contiguous()

        attn_mask = None
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                attn_mask = attention_mask
            else:
                attn_mask = attention_mask < 0
            if mask_mode == "keep_true":
                attn_mask = torch.logical_not(attn_mask)
            attn_mask = attn_mask.contiguous()

        # BNSD_BSND is supported only for Q_S > 1. TreeAttention's profiled
        # prefill/decode shapes are 1024/512, but preserve a safe Q_S=1 fallback.
        emit_bsnd = output_layout == "bsnd" and q.shape[2] > 1

        use_v2 = api_version == "v2" and hasattr(torch_npu, "npu_fused_infer_attention_score_v2")
        if use_v2:
            call_kwargs = dict(
                atten_mask=attn_mask,
                num_query_heads=int(getattr(module.config, "num_attention_heads", q.shape[1])),
                num_key_value_heads=int(getattr(module.config, "num_key_value_heads", k.shape[1])),
                softmax_scale=scale_value,
                input_layout="BNSD_BSND" if emit_bsnd else "BNSD",
                pre_tokens=65535,
                next_tokens=65535,
                sparse_mode=0,
                inner_precise=inner_precise,
                return_softmax_lse=False,
            )
            out = torch_npu.npu_fused_infer_attention_score_v2(q, k, v, **call_kwargs)
        else:
            call_kwargs = dict(
                atten_mask=attn_mask,
                num_heads=int(getattr(module.config, "num_attention_heads", q.shape[1])),
                input_layout="BNSD_BSND" if emit_bsnd else "BNSD",
                num_key_value_heads=int(getattr(module.config, "num_key_value_heads", k.shape[1])),
                pre_tokens=65535,
                next_tokens=65535,
                sparse_mode=0,
                inner_precise=inner_precise,
            )
            if scale_kw == "scale_value":
                call_kwargs["scale_value"] = scale_value
            else:
                call_kwargs["scale"] = scale_value
            out = torch_npu.npu_fused_infer_attention_score(q, k, v, **call_kwargs)

        if isinstance(out, (tuple, list)):
            out = out[0]

        if emit_bsnd:
            return out.contiguous(), None
        return out.transpose(1, 2).contiguous(), None

    npu_fused_infer_attention_forward._treeattention_npu_fused_infer_attention = True
    npu_fused_infer_attention_forward._treeattention_original_attention_forward = original_attention_forward
    return npu_fused_infer_attention_forward


def patch_model_for_npu_fused_infer_attention(
    model: torch.nn.Module,
    mask_mode: str = "masked_true",
    scale_kw: str = "scale",
    api_version: str = "v2",
    output_layout: str = "bsnd",
    inner_precise: int = 0,
) -> Dict[str, int]:
    """Patch Qwen attention dispatch to Ascend fused infer attention."""
    api_version = (api_version or "v2").lower().strip()
    has_v1 = hasattr(torch_npu, "npu_fused_infer_attention_score")
    has_v2 = hasattr(torch_npu, "npu_fused_infer_attention_score_v2")
    stats = {
        "fused_infer_attention_available": int(has_v1),
        "fused_infer_attention_v2_available": int(has_v2),
        "attention_interfaces_patched": 0,
        "attention_forward_globals_patched": 0,
    }
    if not has_v1 and not has_v2:
        print("[NPU Fusion] No fused infer attention API is available; skipping.")
        return stats
    if api_version == "v2" and not has_v2:
        print("[NPU Fusion] v2 requested but unavailable; falling back to v1.")
        api_version = "v1"
    if api_version == "v1" and not has_v1:
        print("[NPU Fusion] v1 requested but unavailable; falling back to v2.")
        api_version = "v2"

    def make_wrapper(old_fn):
        return _make_npu_fused_infer_attention_forward(
            old_fn,
            mask_mode=mask_mode,
            scale_kw=scale_kw,
            api_version=api_version,
            output_layout=output_layout,
            inner_precise=inner_precise,
        )

    def patch_interface_dict(interface_obj, preferred_key: Optional[str] = None) -> bool:
        patched = False
        keys_to_try = []
        if preferred_key:
            keys_to_try.append(preferred_key)
        keys_to_try.extend(["sdpa", "flash_attention_2", "eager"])
        seen = set()
        keys_to_try = [k for k in keys_to_try if not (k in seen or seen.add(k))]
        for key in keys_to_try:
            try:
                old_fn = interface_obj[key]
            except Exception:
                continue
            if getattr(old_fn, "_treeattention_npu_fused_infer_attention", False):
                continue
            try:
                interface_obj[key] = make_wrapper(old_fn)
                patched = True
            except Exception as exc:
                print(f"[NPU Fusion] Could not patch attention interface key={key}: {exc}")
        return patched

    try:
        import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
        interface_obj = getattr(qwen3_modeling, "ALL_ATTENTION_FUNCTIONS", None)
        preferred_key = getattr(model.config, "_attn_implementation", None)
        if interface_obj is not None and patch_interface_dict(interface_obj, preferred_key):
            stats["attention_interfaces_patched"] += 1
    except Exception as exc:
        print(f"[NPU Fusion] Could not patch canonical Qwen3 attention registry: {exc}")

    seen_globals = set()
    for module in model.modules():
        forward = getattr(module, "forward", None)
        fn_globals = getattr(forward, "__globals__", None)
        if not isinstance(fn_globals, dict):
            continue
        gid = id(fn_globals)
        if gid in seen_globals:
            continue
        seen_globals.add(gid)
        interface_obj = fn_globals.get("ALL_ATTENTION_FUNCTIONS")
        if interface_obj is None:
            continue
        preferred_key = getattr(getattr(module, "config", None), "_attn_implementation", None)
        if patch_interface_dict(interface_obj, preferred_key):
            stats["attention_forward_globals_patched"] += 1

    print(
        "[NPU Fusion] Infer-attention patch summary: "
        f"v1={stats['fused_infer_attention_available']} "
        f"v2={stats['fused_infer_attention_v2_available']} "
        f"selected={api_version} output={output_layout} inner_precise={inner_precise} "
        f"registries={stats['attention_interfaces_patched']} "
        f"forward_globals={stats['attention_forward_globals_patched']}"
    )
    return stats


class SliceOptimizedStaticCache(StaticCache):
    """
    NPU Ultimate Optimized Cache for Decode.
    Eliminates Transpose operations by directly mutating pre-allocated tensors.
    """
    def __init__(
        self,
        config,
        max_batch_size,
        max_cache_len,
        device,
        dtype=None,
        prompt_cache_len=None,
        decode_chunk_len=None,
        num_decode_updates=None,
    ):
        super().__init__(config=config, max_batch_size=max_batch_size, max_cache_len=max_cache_len, device=device, dtype=dtype)
        self._custom_max_cache_len = max_cache_len
        self.layer_pointers = [0] * config.num_hidden_layers

        if not hasattr(torch_npu, "scatter_update_"):
            raise RuntimeError(
                "The decode cache requires torch_npu.scatter_update_."
            )
        if prompt_cache_len is None or decode_chunk_len is None or num_decode_updates is None:
            raise ValueError(
                "Scatter-update cache requires prompt_cache_len, decode_chunk_len, "
                "and num_decode_updates."
            )
        self._prompt_cache_len = int(prompt_cache_len)
        self._decode_chunk_len = int(decode_chunk_len)
        self._decode_scatter_indices = tuple(
            torch.full(
                (max_batch_size,),
                self._prompt_cache_len + (step * self._decode_chunk_len),
                dtype=torch.long,
                device=device,
            )
            for step in range(int(num_decode_updates))
        )

        num_heads = getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", 1))
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        resolved_dtype = dtype if dtype is not None else torch.float16

        # Store all K layers and all V layers in two physical banks. Each
        # per-layer unbind result remains a contiguous BNSD tensor. Prefill
        # populates all 28 layers with two strided prefix copies instead of
        # constructing 56 destination slices/ViewCopy operations.
        self.preallocated_keys_bank = torch.zeros(
            (
                config.num_hidden_layers,
                max_batch_size,
                num_heads,
                max_cache_len,
                head_dim,
            ),
            dtype=resolved_dtype,
            device=device,
        )
        self.preallocated_values_bank = torch.zeros_like(
            self.preallocated_keys_bank
        )
        self.preallocated_keys = list(self.preallocated_keys_bank.unbind(0))
        self.preallocated_values = list(self.preallocated_values_bank.unbind(0))
        for i in range(config.num_hidden_layers):
            if hasattr(self, "layers"):
                self.layers[i].keys = self.preallocated_keys[i]
                self.layers[i].values = self.preallocated_values[i]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        seq_len = key_states.shape[2]
        start_idx = self.layer_pointers[layer_idx]
        end_idx = start_idx + seq_len

        # ScatterUpdate consumes one contiguous start index per batch row and
        # infers the update length from key_states/value_states. Unlike Python
        # slice assignment, TorchAir can preserve this as a single cache-write
        # operator instead of functionalizing it into Slice + Concat + ViewCopy.
        scatter_step = (start_idx - self._prompt_cache_len) // self._decode_chunk_len
        scatter_indices = self._decode_scatter_indices[scatter_step]
        torch_npu.scatter_update_(
            self.preallocated_keys[layer_idx], scatter_indices, key_states, -2
        )
        torch_npu.scatter_update_(
            self.preallocated_values[layer_idx], scatter_indices, value_states, -2
        )

        self.layer_pointers[layer_idx] = end_idx

        # Return only the physically used KV prefix instead of the full
        # over-allocated static cache. For fixed bucket/beam decode this keeps
        # shapes static per decode step while avoiding attention over future
        # unused tree slots.
        return (
            self.preallocated_keys[layer_idx][:, :, :end_idx, :],
            self.preallocated_values[layer_idx][:, :, :end_idx, :],
        )


def _norm_epsilon(norm: torch.nn.Module) -> float:
    return float(
        getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    )


def _npu_rms_norm(
    hidden_states: torch.Tensor,
    norm: torch.nn.Module,
) -> torch.Tensor:
    """Apply unquantized RMSNorm through the native Ascend operator."""
    output = torch_npu.npu_rms_norm(
        hidden_states,
        norm.weight,
        _norm_epsilon(norm),
    )
    return output[0] if isinstance(output, (tuple, list)) else output


def _npu_add_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact residual-producing AscendRMSNorm contract used by Qwen3."""
    output = torch_npu.npu_add_rms_norm(
        hidden_states,
        residual,
        norm.weight,
        _norm_epsilon(norm),
    )
    if not isinstance(output, (tuple, list)) or len(output) < 3:
        raise RuntimeError(
            "torch_npu.npu_add_rms_norm must return (normalized, rstd, residual_out) "
            f"for flat prefill; got {type(output)!r}."
        )
    return output[0], output[2]


class FlatPrefillModel(torch.nn.Module):
    """Customized flat-token Qwen3 prefill executor.

    This intentionally does not call the Hugging Face model forward. It keeps
    [tokens, hidden] through every decoder layer, uses F.linear for unquantized
    GEMMs, calls npu_add_rms_norm explicitly, and invokes TND FIA directly.
    These shape and dispatch choices select the intended MatMulV2, RMSNorm, and
    FIA kernels.

    The K/V tensors are handed to bank-backed per-layer BNSD views after the
    last layer while retaining the decode tree-mask contract.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        seq_len: int,
        batch_size: int = 1,
        first_sid_token_ids: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        base_attr = next(
            attr
            for attr in ["model", "transformer", "gemma", "decoder"]
            if hasattr(model, attr)
        )
        head_attr = next(
            attr
            for attr in ["lm_head", "embed_out", "output"]
            if hasattr(model, attr)
        )
        self.base_model = getattr(model, base_attr)
        self.lm_head = getattr(model, head_attr)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.total_tokens = self.batch_size * self.seq_len
        self.cumulative_seq_lengths = [
            (row + 1) * self.seq_len for row in range(self.batch_size)
        ]
        self.num_layers = int(model.config.num_hidden_layers)
        self.num_heads = int(model.config.num_attention_heads)
        self.num_kv_heads = int(model.config.num_key_value_heads)
        self.head_dim = int(
            getattr(
                model.config,
                "head_dim",
                model.config.hidden_size // model.config.num_attention_heads,
            )
        )
        self.hidden_size = int(model.config.hidden_size)
        if self.seq_len <= 0:
            raise ValueError("FlatPrefillModel requires a positive seq_len.")
        if self.batch_size <= 0:
            raise ValueError("FlatPrefillModel requires a positive batch_size.")
        if self.head_dim != 128:
            raise ValueError(
                "The flat prefill QKV/RoPE path requires "
                f"head_dim=128; got {self.head_dim}."
            )
        if len(self.base_model.layers) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} decoder layers, found "
                f"{len(self.base_model.layers)}."
            )

        parameter = next(model.parameters())
        device = parameter.device
        dtype = parameter.dtype
        positions = torch.arange(
            self.seq_len, dtype=torch.long, device=device
        ).repeat(self.batch_size)
        self.register_buffer(
            "flat_row_offsets",
            torch.arange(
                self.batch_size, dtype=torch.long, device=device
            ) * self.seq_len,
            persistent=False,
        )

        # Materialize the configured RoPE once so no Cos/Sin kernels remain in
        # timed prefill.
        rotary = getattr(self.base_model, "rotary_emb", None)
        if rotary is None:
            raise RuntimeError("Could not find the Qwen3 model rotary_emb module.")
        dummy_hidden = torch.empty(
            (1, self.seq_len, self.hidden_size),
            dtype=dtype,
            device=device,
        )
        with torch.no_grad():
            cos, sin = rotary(dummy_hidden, positions.unsqueeze(0))
        cos = cos.reshape(-1, self.head_dim)[: self.seq_len].to(dtype).contiguous()
        sin = sin.reshape(-1, self.head_dim)[: self.seq_len].to(dtype).contiguous()
        self.register_buffer(
            "rope_cos",
            cos.view(1, self.seq_len, 1, self.head_dim),
            persistent=False,
        )
        self.register_buffer(
            "rope_sin",
            sin.view(1, self.seq_len, 1, self.head_dim),
            persistent=False,
        )
        # sparse_mode=3 uses a fixed int8 upper triangle.
        causal_mask = torch.triu(
            torch.ones((2048, 2048), device=device),
            diagonal=1,
        ).to(torch.int8).contiguous()
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        if first_sid_token_ids is not None:
            sid_weight = self.lm_head.weight.index_select(
                0, first_sid_token_ids
            ).detach().contiguous()
            self.register_buffer("sid_lm_weight", sid_weight, persistent=False)
            if getattr(self.lm_head, "bias", None) is not None:
                sid_bias = self.lm_head.bias.index_select(
                    0, first_sid_token_ids
                ).detach().contiguous()
                self.register_buffer("sid_lm_bias", sid_bias, persistent=False)
            else:
                self.sid_lm_bias = None
        else:
            self.sid_lm_weight = None
            self.sid_lm_bias = None

    def _project_qkv(
        self,
        attention: torch.nn.Module,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        packed = attention.qkv_proj
        qkv = F.linear(hidden_states, packed.weight, packed.bias)
        q_size = int(packed.q_out_features)
        kv_size = int(packed.k_out_features)

        query_flat, key_flat, value_flat = qkv.split(
            [q_size, kv_size, kv_size], dim=-1
        )
        query = _npu_rms_norm(
            query_flat.view(
                self.total_tokens, self.num_heads, self.head_dim
            ),
            attention.q_norm,
        )
        key = _npu_rms_norm(
            key_flat.view(
                self.total_tokens, self.num_kv_heads, self.head_dim
            ),
            attention.k_norm,
        )
        value = value_flat.view(
            self.total_tokens, self.num_kv_heads, self.head_dim
        )

        # Apply RoPE as B independent BSND sequences, then flatten back to TND.
        # This repeats positions 0..S-1 for every prompt instead of treating
        # the concatenated token stream as one long sequence.
        query, key = torch_npu.npu_apply_rotary_pos_emb(
            query.view(
                self.batch_size, self.seq_len, self.num_heads, self.head_dim
            ),
            key.view(
                self.batch_size,
                self.seq_len,
                self.num_kv_heads,
                self.head_dim,
            ),
            self.rope_cos,
            self.rope_sin,
        )
        return (
            query.reshape(self.total_tokens, self.num_heads, self.head_dim),
            key.reshape(
                self.total_tokens, self.num_kv_heads, self.head_dim
            ),
            value,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        static_cache_keys_bank: torch.Tensor,
        static_cache_values_bank: torch.Tensor,
        last_token_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Keep the token axis flat throughout the executor.
        hidden_states = self.base_model.embed_tokens(input_ids.reshape(-1))
        residual = None
        captured_keys = []
        captured_values = []

        for layer in self.base_model.layers:
            if residual is None:
                residual = hidden_states
                hidden_states = _npu_rms_norm(
                    hidden_states, layer.input_layernorm
                )
            else:
                hidden_states, residual = _npu_add_rms_norm(
                    hidden_states,
                    residual,
                    layer.input_layernorm,
                )

            attention = layer.self_attn
            query, key, value = self._project_qkv(attention, hidden_states)
            captured_keys.append(key)
            captured_values.append(value)

            attention_output = torch_npu.npu_fused_infer_attention_score(
                query=query,
                key=key,
                value=value,
                atten_mask=self.causal_mask,
                actual_seq_lengths=self.cumulative_seq_lengths,
                actual_seq_lengths_kv=self.cumulative_seq_lengths,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_kv_heads,
                input_layout="TND",
                block_size=128,
                scale=float(attention.scaling),
                sparse_mode=3,
            )
            if isinstance(attention_output, (tuple, list)):
                attention_output = attention_output[0]
            attention_output = attention_output.reshape(
                self.total_tokens, self.hidden_size
            )
            hidden_states = F.linear(
                attention_output,
                attention.o_proj.weight,
                attention.o_proj.bias,
            )

            hidden_states, residual = _npu_add_rms_norm(
                hidden_states,
                residual,
                layer.post_attention_layernorm,
            )
            mlp = layer.mlp
            if not hasattr(mlp, "gate_up_proj"):
                raise RuntimeError(
                    "Flat prefill requires the packed gate_up_proj installed "
                    "before constructing FlatPrefillModel."
                )
            gate_up = F.linear(
                hidden_states,
                mlp.gate_up_proj.weight,
                mlp.gate_up_proj.bias,
            )
            hidden_states = torch_npu.npu_swiglu(gate_up)
            if isinstance(hidden_states, (tuple, list)):
                hidden_states = hidden_states[0]
            hidden_states = F.linear(
                hidden_states,
                mlp.down_proj.weight,
                mlp.down_proj.bias,
            )

        hidden_states, _ = _npu_add_rms_norm(
            hidden_states,
            residual,
            self.base_model.norm,
        )

        if last_token_indices is None:
            raise ValueError("Flat prefill requires last_token_indices.")
        # Prompts are right padded. Convert each row-relative final-token index
        # into the concatenated TND token space.
        flat_last_token_indices = (
            last_token_indices.reshape(-1).to(dtype=torch.long)
            + self.flat_row_offsets
        )
        last_token_hidden = torch.index_select(
            hidden_states,
            0,
            flat_last_token_indices,
        )
        if self.sid_lm_weight is None:
            logits = F.linear(
                last_token_hidden,
                self.lm_head.weight,
                getattr(self.lm_head, "bias", None),
            )
        else:
            logits = F.linear(
                last_token_hidden,
                self.sid_lm_weight,
                self.sid_lm_bias,
            )

        # Stack and transpose each token-major bank once, then populate the
        # bank-backed BNSD views with one prefix copy for K and one for V.
        # Keeping K and V separate avoids ConcatD while collapsing 56
        # destination Slice/ViewCopy pairs to two bank-level pairs.
        captured_keys_bnsd = torch.stack(tuple(captured_keys), dim=0).view(
            self.num_layers,
            self.batch_size,
            self.seq_len,
            self.num_kv_heads,
            self.head_dim,
        ).permute(0, 1, 3, 2, 4).contiguous()
        captured_values_bnsd = torch.stack(
            tuple(captured_values), dim=0
        ).view(
            self.num_layers,
            self.batch_size,
            self.seq_len,
            self.num_kv_heads,
            self.head_dim,
        ).permute(0, 1, 3, 2, 4).contiguous()
        captured_keys_bnsd = captured_keys_bnsd.to(
            dtype=static_cache_keys_bank.dtype
        )
        captured_values_bnsd = captured_values_bnsd.to(
            dtype=static_cache_values_bank.dtype
        )
        static_cache_keys_bank[:, :, :, : self.seq_len, :].copy_(
            captured_keys_bnsd
        )
        static_cache_values_bank[:, :, :, : self.seq_len, :].copy_(
            captured_values_bnsd
        )
        return logits


class StaticACLGraphPrefillRunner:
    """Fixed-address raw ACL-graph capture for the flat prefill executor."""

    def __init__(self, module: torch.nn.Module, name: str):
        self.module = module
        self.name = name
        self.graph = None
        self.static_input = None
        self.static_cache_ptrs = None
        self.static_output = None
        self.static_last_token_indices = None
        self.capture_failed = False

    def __call__(
        self,
        input_ids: torch.Tensor,
        static_cache_keys_bank: torch.Tensor,
        static_cache_values_bank: torch.Tensor,
        last_token_indices: torch.Tensor,
    ) -> torch.Tensor:
        module_args = (
            input_ids,
            static_cache_keys_bank,
            static_cache_values_bank,
            last_token_indices,
        )
        if self.capture_failed:
            return self.module(*module_args)

        if self.graph is None:
            self.static_input = torch.empty_like(input_ids)
            self.static_input.copy_(input_ids)
            self.static_last_token_indices = torch.empty_like(
                last_token_indices
            )
            self.static_last_token_indices.copy_(last_token_indices)
            static_module_args = (
                self.static_input,
                static_cache_keys_bank,
                static_cache_values_bank,
                self.static_last_token_indices,
            )
            self.static_cache_ptrs = (
                static_cache_keys_bank.data_ptr(),
                static_cache_values_bank.data_ptr(),
            )
            try:
                # Two eager runs settle operator workspaces and any lazy kernel
                # compilation before ACL capture.
                with torch.no_grad():
                    self.module(*static_module_args)
                    self.module(*static_module_args)
                torch.npu.synchronize()

                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    self.static_output = self.module(*static_module_args)
                torch.npu.synchronize()
                self.graph = graph
                print(
                    f"[ACL Graph] Captured flat prefill graph: {self.name}."
                )
                return self.static_output
            except Exception as exc:
                self.capture_failed = True
                self.graph = None
                print(
                    "[ACL Graph] Prefill capture failed; falling back to flat eager "
                    f"execution: {exc}"
                )
                return self.module(*module_args)

        cache_ptrs = (
            static_cache_keys_bank.data_ptr(),
            static_cache_values_bank.data_ptr(),
        )
        if cache_ptrs != self.static_cache_ptrs:
            raise RuntimeError(
                "ACL prefill replay received a different KV-cache address. "
                "Use one persistent cache allocation per bucket."
            )
        self.static_input.copy_(input_ids)
        self.static_last_token_indices.copy_(last_token_indices)
        self.graph.replay()
        return self.static_output


class TreeDecodeLoop(torch.nn.Module):
    """Compiled beam-search loop for configurable token counts and vocabulary."""

    def __init__(
        self,
        model: torch.nn.Module,
        sid_token_ids_by_step: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.model = model
        self.vocab_size = int(model.config.vocab_size)
        base_attr = next(
            attr
            for attr in ["model", "transformer", "gemma", "decoder"]
            if hasattr(model, attr)
        )
        head_attr = next(
            attr
            for attr in ["lm_head", "embed_out", "output"]
            if hasattr(model, attr)
        )
        self.base_model = getattr(model, base_attr)
        self.lm_head = getattr(model, head_attr)

        if sid_token_ids_by_step is None:
            self.sid_token_ids_by_step = None
        else:
            self.register_buffer(
                "sid_token_ids_by_step",
                sid_token_ids_by_step,
                persistent=False,
            )

    def forward(
        self,
        current_tokens,
        running_mask,
        parent_indices,
        beam_scores,
        static_cache,
        prompt_len,
        actual_lens,
        max_tokens,
        precomputed_unmasks,
        precomputed_cache_positions,
        beam_identity,
    ):
        batch_size, beam_width = current_tokens.shape
        device = current_tokens.device
        history = torch.empty(
            (max_tokens, batch_size, beam_width),
            dtype=torch.long,
            device=device,
        )
        generated_tokens = torch.empty_like(history)
        history[0] = beam_identity
        generated_tokens[0] = current_tokens
        actual_lens = actual_lens.to(device=device, dtype=torch.long)

        for step in range(1, max_tokens):
            position_ids = (
                actual_lens.view(batch_size, 1) + (step - 1)
            ).expand(batch_size, beam_width)
            cache_positions = precomputed_cache_positions[step - 1]

            max_tree_len = running_mask.shape[-1]
            if batch_size == 1:
                flat_parent_indices = parent_indices.reshape(-1)
            else:
                batch_offsets = (
                    torch.arange(
                        batch_size,
                        dtype=parent_indices.dtype,
                        device=device,
                    ).unsqueeze(1)
                    * beam_width
                )
                flat_parent_indices = (
                    parent_indices + batch_offsets
                ).reshape(-1)

            running_mask = torch.index_select(
                running_mask.reshape(-1, max_tree_len),
                dim=0,
                index=flat_parent_indices,
            ).view(batch_size, beam_width, max_tree_len)
            running_mask = torch.logical_and(
                running_mask,
                precomputed_unmasks[step - 1],
            )
            used_cache_len = prompt_len + (step * beam_width)
            attention_mask = running_mask[:, :, :used_cache_len].unsqueeze(1)

            if self.sid_token_ids_by_step is None:
                outputs = self.model(
                    input_ids=current_tokens,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    past_key_values=static_cache,
                    cache_position=cache_positions,
                    use_cache=True,
                )
                next_logits = outputs.logits
                candidate_size = self.vocab_size
                token_ids = None
            else:
                outputs = self.base_model(
                    input_ids=current_tokens,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    past_key_values=static_cache,
                    cache_position=cache_positions,
                    use_cache=True,
                    return_dict=False,
                )
                token_ids = self.sid_token_ids_by_step[step]
                sid_weight = self.lm_head.weight.index_select(0, token_ids)
                next_logits = torch.matmul(outputs[0], sid_weight.t())
                if getattr(self.lm_head, "bias", None) is not None:
                    sid_bias = self.lm_head.bias.index_select(0, token_ids)
                    next_logits = next_logits + sid_bias
                candidate_size = next_logits.shape[-1]

            next_log_probs = F.log_softmax(next_logits, dim=-1)
            candidate_scores = (
                beam_scores.unsqueeze(2) + next_log_probs
            ).reshape(batch_size, -1)
            beam_scores, topk_indices = torch.topk(
                candidate_scores,
                beam_width,
                dim=-1,
            )
            parent_indices = topk_indices // candidate_size
            local_token_indices = topk_indices % candidate_size

            if token_ids is None:
                current_tokens = local_token_indices
            else:
                current_tokens = torch.index_select(
                    token_ids,
                    dim=0,
                    index=local_token_indices.reshape(-1),
                ).view(batch_size, beam_width)

            history[step] = parent_indices
            generated_tokens[step] = current_tokens

        return generated_tokens, history, beam_scores


class ThreeTokenSidDecodeLoop(torch.nn.Module):
    """Specialized exact decode loop for the fixed OpenOneRec SID body path.

    This fast path is intentionally narrow:
      - max_tokens == 3
      - SID-restricted decoding is enabled
      - prompts already end with <|sid_begin|>

    It preserves the target-model beam search result but removes generic loop
    machinery, skips the first-step parent-mask gather, and returns final
    [batch, beam, 3] int32 sequences directly. No identity history is returned:
    the sequence is already in final beam order and can be copied to the host
    with one D2H operation.
    """
    def __init__(self, model, sid_token_ids_by_step: torch.Tensor):
        super().__init__()
        base_attr = next(attr for attr in ["model", "transformer", "gemma", "decoder"] if hasattr(model, attr))
        head_attr = next(attr for attr in ["lm_head", "embed_out", "output"] if hasattr(model, attr))
        self.base_model = getattr(model, base_attr)
        self.lm_head = getattr(model, head_attr)
        self.register_buffer(
            "sid_token_ids_by_step",
            sid_token_ids_by_step,
            persistent=False,
        )

    def _restricted_logits(self, hidden_states: torch.Tensor, step_idx: int) -> torch.Tensor:
        sid_token_ids = self.sid_token_ids_by_step[step_idx]
        sid_weight = self.lm_head.weight.index_select(0, sid_token_ids)
        logits = torch.matmul(hidden_states, sid_weight.t())
        if getattr(self.lm_head, "bias", None) is not None:
            sid_bias = self.lm_head.bias.index_select(0, sid_token_ids)
            logits = logits + sid_bias
        return logits

    @staticmethod
    def _batch_gather(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        batch_size = values.shape[0]
        beam_width = values.shape[1]
        tail_shape = values.shape[2:]
        if batch_size == 1:
            flat_indices = indices.reshape(-1)
        else:
            batch_offsets = (
                torch.arange(batch_size, dtype=indices.dtype, device=indices.device)
                .unsqueeze(1)
                * beam_width
            )
            flat_indices = (indices + batch_offsets).reshape(-1)
        flat_values = values.reshape(batch_size * beam_width, *tail_shape)
        selected = torch.index_select(flat_values, dim=0, index=flat_indices)
        return selected.reshape(*indices.shape, *tail_shape)

    def forward(
        self,
        current_tokens,
        running_mask,
        parent_indices,
        beam_scores,
        static_cache,
        prompt_len,
        actual_lens,
        max_tokens,
        precomputed_unmasks,
        precomputed_cache_positions,
        beam_identity,
    ):
        if max_tokens != 3:
            raise RuntimeError("ThreeTokenSidDecodeLoop requires max_tokens == 3.")

        batch_size, beam_width = current_tokens.shape
        actual_lens = actual_lens.to(device=current_tokens.device, dtype=torch.long)

        # ------------------------------------------------------------------
        # Step 1: a -> b. Initial parent masks are identical across beams, so
        # skip the generic parent-index gather of all-zero parent_indices.
        # ------------------------------------------------------------------
        a_tokens = current_tokens
        a_scores = beam_scores

        pos_a = actual_lens.view(batch_size, 1).expand(batch_size, beam_width)
        cache_pos_a = precomputed_cache_positions[0]

        if running_mask.dtype == torch.bool:
            mask_a = torch.logical_and(running_mask, precomputed_unmasks[0])
        else:
            mask_a = torch.maximum(running_mask, precomputed_unmasks[0])
        used_len_a = prompt_len + beam_width
        hf_mask_a = mask_a[:, :, :used_len_a].unsqueeze(1)

        outputs_a = self.base_model(
            input_ids=a_tokens,
            position_ids=pos_a,
            attention_mask=hf_mask_a,
            past_key_values=static_cache,
            cache_position=cache_pos_a,
            use_cache=True,
            return_dict=False,
        )
        hidden_a = outputs_a[0]
        b_logits = self._restricted_logits(hidden_a, step_idx=1)
        b_log_probs = F.log_softmax(b_logits, dim=-1)
        b_candidate_scores = a_scores.unsqueeze(2) + b_log_probs
        b_scores, b_topk_flat = torch.topk(b_candidate_scores.reshape(batch_size, -1), beam_width, dim=-1)

        sid_vocab_size = b_logits.shape[-1]
        parent_b = b_topk_flat // sid_vocab_size
        b_local = b_topk_flat % sid_vocab_size
        b_tokens = torch.index_select(
            self.sid_token_ids_by_step[1],
            dim=0,
            index=b_local.reshape(-1),
        ).view(batch_size, beam_width)
        a_tokens_for_b = self._batch_gather(a_tokens, parent_b)

        # ------------------------------------------------------------------
        # Step 2: b -> c. Gather the step-1 mask by parent_b, unmask this
        # step's b slots, then score c candidates.
        # ------------------------------------------------------------------
        pos_b = (actual_lens.view(batch_size, 1) + 1).expand(batch_size, beam_width)
        cache_pos_b = precomputed_cache_positions[1]

        max_tree_len = mask_a.shape[-1]
        if batch_size == 1:
            flat_parent_b = parent_b.reshape(-1)
        else:
            batch_offsets = (
                torch.arange(batch_size, dtype=parent_b.dtype, device=parent_b.device)
                .unsqueeze(1)
                * beam_width
            )
            flat_parent_b = (parent_b + batch_offsets).reshape(-1)

        mask_b_base = torch.index_select(
            mask_a.reshape(-1, max_tree_len),
            dim=0,
            index=flat_parent_b,
        ).view(batch_size, beam_width, max_tree_len)

        if running_mask.dtype == torch.bool:
            mask_b = torch.logical_and(mask_b_base, precomputed_unmasks[1])
        else:
            mask_b = torch.maximum(mask_b_base, precomputed_unmasks[1])
        used_len_b = prompt_len + (2 * beam_width)
        hf_mask_b = mask_b[:, :, :used_len_b].unsqueeze(1)

        outputs_b = self.base_model(
            input_ids=b_tokens,
            position_ids=pos_b,
            attention_mask=hf_mask_b,
            past_key_values=static_cache,
            cache_position=cache_pos_b,
            use_cache=True,
            return_dict=False,
        )
        hidden_b = outputs_b[0]
        c_logits = self._restricted_logits(hidden_b, step_idx=2)
        c_log_probs = F.log_softmax(c_logits, dim=-1)
        c_candidate_scores = b_scores.unsqueeze(2) + c_log_probs
        final_scores, c_topk_flat = torch.topk(c_candidate_scores.reshape(batch_size, -1), beam_width, dim=-1)

        sid_vocab_size = c_logits.shape[-1]
        parent_c = c_topk_flat // sid_vocab_size
        c_local = c_topk_flat % sid_vocab_size
        c_tokens = torch.index_select(
            self.sid_token_ids_by_step[2],
            dim=0,
            index=c_local.reshape(-1),
        ).view(batch_size, beam_width)

        a_final = self._batch_gather(a_tokens_for_b, parent_c)
        b_final = self._batch_gather(b_tokens, parent_c)

        final_sequences = torch.stack((a_final, b_final, c_tokens), dim=-1).to(
            dtype=torch.int32
        )
        return final_sequences, final_scores


class TreeAttentionGenerator:
    def __init__(
        self,
        model_path,
        beam_width=1024,
        max_tokens=3,
        batch_size=1,
        bucket_lengths=(128, 256, 512, 1024, 10880),
        model_dtype="auto",
        sid_restricted_decode=True,
    ):
        self.device = torch.device("npu")
        self.beam_width = int(beam_width)
        self.max_tokens = int(max_tokens)
        self.batch_size = int(batch_size)
        self.bucket_lengths = sorted(bucket_lengths)
        self.sid_restricted_decode = bool(sid_restricted_decode)
        if self.beam_width < 1:
            raise ValueError("beam_width must be at least 1.")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        print("[Decode] Using fused infer attention with combined Q/K RoPE.")
        self.model_dtype_name = str(model_dtype or "auto")
        print(
            "[Prefill] Batched flat-token TND executor enabled; "
            f"batch_size={self.batch_size}, execution=aclgraph."
        )
        print(
            "[Prefill] Padding-aware execution enabled: prompts are right "
            "padded and logits are selected at actual_len - 1."
        )
        print(f"Loading model and tokenizer from: {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # TND does not support left padding. Right padding keeps every real
        # token causally independent of the padded suffix.
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        resolved_model_dtype = _resolve_model_torch_dtype(self.model_dtype_name)
        print(f"[Backend Align] Loading model with torch_dtype={resolved_model_dtype}.")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=resolved_model_dtype,
            local_files_only=True,
            attn_implementation="sdpa",
            trust_remote_code=True
        ).to(self.device)
        self.dtype = self.model.dtype

        if self.dtype not in {
            torch.float16,
            torch.bfloat16,
        }:
            raise ValueError(
                "Packed QKV + combined RoPE requires FP16 or BF16; "
                f"the loaded model dtype is {self.dtype}."
            )
        self.npu_fusion_stats = install_npu_norm_and_mlp_fusions(self.model)
        self.npu_fusion_stats.update(
            install_packed_prefill_qkv(self.model)
        )
        self.npu_fusion_stats.update(
            patch_model_for_npu_fused_infer_attention(
                self.model,
                mask_mode="masked_true",
                scale_kw="scale",
                api_version="v2",
                output_layout="bsnd",
                inner_precise=0,
            )
        )
        self.npu_fusion_stats.update(
            patch_model_for_separate_qkv_combined_rope_decode(self.model)
        )

        print("Configuring the TorchAir decode graph...")
        config = CompilerConfig()
        config.experimental_config.frozen_parameter = True
        config.experimental_config.enable_view_optimize = True
        config.experimental_config.tiling_schedule_optimize = True
        config.experimental_config.cc_parallel_enable = True
        config.experimental_config.pattern_fusion_pass = True
        config.experimental_config.remove_noop_ops = True
        config.mode = "max-autotune"

        if hasattr(config.experimental_config, "npu_graph_memory_manager_config"):
            config.experimental_config.npu_graph_memory_manager_config.enable = False
        elif hasattr(config.experimental_config, "memory_config"):
            config.experimental_config.memory_config.memory_reuse_policy = 0

        script_dir = os.path.dirname(os.path.abspath(__file__))
        fusion_switch_path = os.path.join(script_dir, "fusion_switch.json")
        if not os.path.exists(fusion_switch_path):
            raise FileNotFoundError(f"Fusion switch file not found: {fusion_switch_path}")
        config.fusion_config.fusion_switch_file = fusion_switch_path

        decode_backend = torchair.get_npu_backend(compiler_config=config)
        print("[Compile] Prefill uses ACL graph capture; decode uses TorchAir.")

        if self.sid_restricted_decode:
            self.sid_token_ids_by_step = self._build_sid_token_ids_by_step(
                sid_vocab_size=8192
            ).to(self.device)
            first_sid_token_ids = self.sid_token_ids_by_step[0]
        else:
            self.sid_token_ids_by_step = None
            first_sid_token_ids = None

        self.use_three_token_sid_loop = (
            self.sid_restricted_decode and self.max_tokens == 3
        )
        if self.use_three_token_sid_loop:
            decode_loop = ThreeTokenSidDecodeLoop(
                model=self.model,
                sid_token_ids_by_step=self.sid_token_ids_by_step,
            )
            print("[Decode] Using the unrolled three-token SID decode loop.")
        else:
            decode_loop = TreeDecodeLoop(
                model=self.model,
                sid_token_ids_by_step=self.sid_token_ids_by_step,
            )
            vocabulary = "SID-restricted" if self.sid_restricted_decode else "full-vocabulary"
            print(
                f"[Decode] Using the configurable {vocabulary} decode loop "
                f"for {self.max_tokens} token(s)."
            )
        self.compiled_decode_loop = torch.compile(
            decode_loop,
            backend=decode_backend,
        )

        print("Pre-computing static unmasks for all buckets to avoid H2D syncs...")
        self.bucket_unmasks = {}
        for b_len in self.bucket_lengths:
            max_tree_len = b_len + ((self.max_tokens - 1) * self.beam_width)

            unmasks_cpu = torch.ones(
                (self.max_tokens - 1, self.batch_size, self.beam_width, max_tree_len),
                dtype=torch.bool,
                device="cpu"
            )
            for step in range(1, self.max_tokens):
                for b in range(self.beam_width):
                    unmask_idx = b_len + (step - 1) * self.beam_width + b
                    unmasks_cpu[step - 1, :, b, unmask_idx] = False
            self.bucket_unmasks[b_len] = unmasks_cpu.to(self.device)

        print("[NPU Fusion] Using precomputed bool attention masks (True=masked).")

        self.cache_pool = {
            b_len: SliceOptimizedStaticCache(
                config=self.model.config, max_batch_size=self.batch_size,
                max_cache_len=b_len + ((self.max_tokens - 1) * self.beam_width),
                device=self.device, dtype=self.dtype,
                prompt_cache_len=b_len,
                decode_chunk_len=self.beam_width,
                num_decode_updates=self.max_tokens - 1,
            ) for b_len in self.bucket_lengths
        }
        print(
            "[Decode KV] ScatterUpdate cache append enabled; "
            "using the dense BNSD cache and FIA prefix contract."
        )
        self.prefill_runners = {}
        for target_len in self.bucket_lengths:
            flat_prefill = FlatPrefillModel(
                self.model,
                seq_len=target_len,
                batch_size=self.batch_size,
                first_sid_token_ids=first_sid_token_ids,
            )
            self.prefill_runners[target_len] = StaticACLGraphPrefillRunner(
                flat_prefill,
                name=f"qwen3-prefill-{target_len}",
            )
        print(
            "[Prefill] Flat-token TND sparse_mode=3 path; prompt KV uses two "
            "bank-level cache copies."
        )

        # Boundary-cleanup constants. These replace per-request zeros and
        # per-decode-step Range ops visible between prefill and decode.
        self.zero_parent_indices = torch.zeros(
            (self.batch_size, self.beam_width), dtype=torch.long, device=self.device
        )
        self.beam_identity = torch.arange(
            self.beam_width, dtype=torch.long, device=self.device
        ).unsqueeze(0).expand(self.batch_size, self.beam_width)
        self.bucket_cache_positions = {}
        for b_len in self.bucket_lengths:
            cache_pos_rows = []
            for step in range(1, self.max_tokens):
                start_idx = b_len + (step - 1) * self.beam_width
                end_idx = b_len + step * self.beam_width
                cache_pos_rows.append(
                    torch.arange(start_idx, end_idx, dtype=torch.long, device=self.device)
                )
            if cache_pos_rows:
                self.bucket_cache_positions[b_len] = torch.stack(
                    cache_pos_rows,
                    dim=0,
                )
            else:
                self.bucket_cache_positions[b_len] = torch.empty(
                    (0, self.beam_width),
                    dtype=torch.long,
                    device=self.device,
                )

        self._warmup_buckets()

    def _warmup_buckets(self):
        print("\n--- Initiating Pre-Compilation Warmup ---")
        for target_len in self.bucket_lengths:
            print(f"Warming up graph for bucket length: {target_len} tokens...")
            warmup_tokens = torch.arange(target_len, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1)
            warmup_tokens = warmup_tokens % 100 + 1
            pad_len = min(1, target_len // 8)
            dummy_mask = torch.ones((self.batch_size, target_len), dtype=torch.long, device=self.device)
            dummy_mask[:, target_len - pad_len:] = 0

            warmup_actual_lens = torch.full((self.batch_size,), target_len - pad_len, dtype=torch.long, device=self.device)
            state = self._run_prefill(
                warmup_tokens,
                target_len,
                dummy_mask,
                warmup_actual_lens,
            )
            sequences, _ = self._run_decode(state)

            _ = sequences[0, 0, -1].item()
            torch.npu.synchronize()

        print("--- Warmup Complete. All graphs cached! ---\n")

    def _build_sid_token_ids_by_step(self, sid_vocab_size: int = 8192):
        """
        Build fixed candidate token-id tables for SID-restricted decoding.

        The first generated token is still selected by the prefill stage using the
        full vocabulary. In OpenOneRec this token is usually <|sid_begin|>. The
        decode loop then restricts later tokens by SID group:
            decode step 1 -> <s_a_0> ... <s_a_8191>
            decode step 2 -> <s_b_0> ... <s_b_8191>
            decode step 3 -> <s_c_0> ... <s_c_8191>

        Returns:
            Tensor with shape [max_tokens, sid_vocab_size], where row 0
            contains <s_a_*>, row 1 contains <s_b_*>, and row 2 contains <s_c_*>.
            Row 0 is used by the prefill-selected first generated token when
            prompts already end with <|sid_begin|>.
        """
        sid_groups = ["s_a", "s_b", "s_c"]
        rows = []

        for decode_step in range(self.max_tokens):
            group_name = sid_groups[min(decode_step, len(sid_groups) - 1)]

            token_ids = []
            missing = []
            for i in range(sid_vocab_size):
                token = f"<{group_name}_{i}>"
                token_id = self.tokenizer.convert_tokens_to_ids(token)

                if token_id is None or (
                    self.tokenizer.unk_token_id is not None
                    and token_id == self.tokenizer.unk_token_id
                ):
                    missing.append(token)
                token_ids.append(token_id)

            if missing:
                raise ValueError(
                    f"Missing SID tokens for group {group_name}. "
                    f"Examples: {missing[:5]}"
                )

            rows.append(torch.tensor(token_ids, dtype=torch.long))

        return torch.stack(rows, dim=0)

    def _get_target_bucket(self, actual_len):
        for b_len in self.bucket_lengths:
            if actual_len <= b_len:
                return b_len
        raise ValueError(f"Prompt length ({actual_len}) exceeds the largest configured bucket ({self.bucket_lengths[-1]}).")

    def _render_chat_prompt(self, prompt: str, enable_thinking: bool) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def _run_prefill(self, padded_input_ids, target_len, prefill_mask, actual_lens):
        max_tree_len = target_len + ((self.max_tokens - 1) * self.beam_width)
        static_cache = self.cache_pool[target_len]
        static_cache.layer_pointers = [0] * self.model.config.num_hidden_layers

        runner = self.prefill_runners[target_len]
        with torch.no_grad():
            logits = runner(
                padded_input_ids,
                static_cache.preallocated_keys_bank,
                static_cache.preallocated_values_bank,
                actual_lens - 1,
            )

        for layer_idx in range(self.model.config.num_hidden_layers):
            static_cache.layer_pointers[layer_idx] = target_len

        log_probs = F.log_softmax(logits, dim=-1)
        beam_scores, topk_indices = torch.topk(log_probs, self.beam_width, dim=-1)
        if self.sid_restricted_decode:
            topk_indices = torch.index_select(
                self.sid_token_ids_by_step[0],
                dim=0,
                index=topk_indices.view(-1),
            ).view(self.batch_size, self.beam_width)

        running_mask = torch.ones(
            (self.batch_size, self.beam_width, max_tree_len),
            device=self.device,
            dtype=torch.bool,
        )
        running_mask[:, :, :target_len] = (prefill_mask != 1).unsqueeze(1)

        precomputed_unmasks = self.bucket_unmasks[target_len]
        parent_indices = self.zero_parent_indices

        return {
            "static_cache": static_cache,
            "current_tokens": topk_indices,
            "running_mask": running_mask,
            "parent_indices": parent_indices,
            "beam_scores": beam_scores,
            "prompt_len": target_len,
            "actual_lens": actual_lens.to(device=self.device, dtype=torch.long),
            "precomputed_cache_positions": self.bucket_cache_positions[target_len],
            "precomputed_unmasks": precomputed_unmasks,
            "beam_identity": self.beam_identity,
            "device": self.device
        }

    def _run_decode(self, state):
        with torch.no_grad():
            if self.use_three_token_sid_loop:
                final_sequences, beam_scores = self.compiled_decode_loop(
                    current_tokens=state["current_tokens"],
                    running_mask=state["running_mask"],
                    parent_indices=state["parent_indices"],
                    beam_scores=state["beam_scores"],
                    static_cache=state["static_cache"],
                    prompt_len=state["prompt_len"],
                    actual_lens=state["actual_lens"],
                    max_tokens=self.max_tokens,
                    precomputed_unmasks=state["precomputed_unmasks"],
                    precomputed_cache_positions=state["precomputed_cache_positions"],
                    beam_identity=state["beam_identity"],
                )
            else:
                generated_tokens, history, beam_scores = self.compiled_decode_loop(
                    current_tokens=state["current_tokens"],
                    running_mask=state["running_mask"],
                    parent_indices=state["parent_indices"],
                    beam_scores=state["beam_scores"],
                    static_cache=state["static_cache"],
                    prompt_len=state["prompt_len"],
                    actual_lens=state["actual_lens"],
                    max_tokens=self.max_tokens,
                    precomputed_unmasks=state["precomputed_unmasks"],
                    precomputed_cache_positions=state["precomputed_cache_positions"],
                    beam_identity=state["beam_identity"],
                )
                final_sequences = self._reconstruct_sequences(
                    generated_tokens,
                    history,
                )
        return final_sequences, beam_scores

    def _reconstruct_sequences(self, generated_tokens, history):
        generated_tokens_cpu = generated_tokens.cpu()
        history_cpu = history.cpu()
        final_sequences = torch.empty(
            (self.batch_size, self.beam_width, self.max_tokens),
            dtype=torch.long,
            device="cpu",
        )
        beam_indices = torch.arange(
            self.beam_width,
            dtype=torch.long,
            device="cpu",
        ).unsqueeze(0).expand(self.batch_size, self.beam_width)

        for step in range(self.max_tokens - 1, -1, -1):
            final_sequences[:, :, step] = torch.gather(
                generated_tokens_cpu[step],
                1,
                beam_indices,
            )
            if step > 0:
                beam_indices = torch.gather(
                    history_cpu[step],
                    1,
                    beam_indices,
                )
        return final_sequences

    def print_top_beams(self, sequences, scores, top_n=5):
        top_n = min(int(top_n), self.beam_width)
        scores_cpu = scores[0, :top_n].float().cpu().tolist()
        print(f"\nTop {top_n} beam outputs:")
        for rank in range(top_n):
            decoded_text = self.tokenizer.decode(
                sequences[0, rank],
                skip_special_tokens=True,
            )
            print(
                f" Rank {rank + 1} "
                f"(Score: {scores_cpu[rank]:.2f}): {decoded_text}"
            )

    def generate(self, prompts: list[str], enable_thinking: bool = False, print_results: bool = True):
        if len(prompts) != self.batch_size:
            raise ValueError(f"Expected batch size {self.batch_size}, but got {len(prompts)} prompts.")

        templated_prompts = [
            self._render_chat_prompt(prompt, enable_thinking)
            for prompt in prompts
        ]

        t0 = time.time()

        inputs = self.tokenizer(templated_prompts, return_tensors="pt", padding=True)
        # Compute per-row semantic lengths on CPU before moving masks to NPU.
        # This removes a boundary ReduceSum op from the prefill -> decode path.
        actual_lens = inputs.attention_mask.sum(dim=1).to(self.device, dtype=torch.long)
        raw_input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        actual_len = raw_input_ids.shape[1]

        target_len = self._get_target_bucket(actual_len)

        padded_input_ids = torch.full((self.batch_size, target_len), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device)
        padded_input_ids[:, :actual_len] = raw_input_ids

        prefill_mask = torch.zeros((self.batch_size, target_len), dtype=torch.long, device=self.device)
        prefill_mask[:, :actual_len] = attention_mask

        state = self._run_prefill(
            padded_input_ids,
            target_len,
            prefill_mask,
            actual_lens,
        )
        final_sequences, scores = self._run_decode(state)
        seqs = final_sequences.cpu()
        total_time = time.time() - t0

        if print_results:
            print(f"\nActual Max Len: {actual_len} | Bucket Used: {target_len}")
            self.print_top_beams(seqs, scores)

        print("\ne2eTime", total_time)
        return seqs, scores, total_time


def get_profiler(
    wait=0,
    warmup=0,
    active=1,
    repeat=1,
    skip_first=0,
    trace_save_dir=f"./profile_trace/",
):
    """
    Gets a configured profiler instance.
    """
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        data_simplification=False,
        export_type=torch_npu.profiler.ExportType.Text,

    )

    profiler = torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
            skip_first=skip_first,
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(trace_save_dir),
        profile_memory=True,
        experimental_config=experimental_config,
    )
    return profiler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ascend NPU Tree Attention Beam Search")

    # ==================== Model Arguments ====================
    parser.add_argument("--model", type=str, required=True, help="Path to the model")
    parser.add_argument("--dtype", type=str, default=None, choices=["half", "bfloat16", "float16", "float32", "auto"],
                        help="Model data type")

    # ==================== Input Arguments ====================
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt text")
    parser.add_argument("--prompts-file", type=str, default=None,
                        help="JSON file with list of prompts")

    parser.add_argument("--beam-width", type=int, default=4,
                        help="Beam width for item generation")
    parser.add_argument("--max-tokens", type=int, default=3,
                        help="Number of tokens to generate")
    parser.add_argument(
        "--sid-restricted-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict each generation step to its 8,192 valid SID tokens",
    )
    parser.add_argument(
        "--print-top-5",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print the top five beams produced by the profiled generation",
    )
    parser.add_argument("--bucket-lengths", type=str, default="1024",
                        help="Comma-separated TreeAttention bucket lengths, e.g. 1024 or 1024,2048")
    parser.add_argument(
        "--profile-output-dir",
        type=str,
        default="./profile_trace",
        help="Directory for profiler traces",
    )

    args = parser.parse_args()

    bucket_lengths = [int(x.strip()) for x in args.bucket_lengths.split(",") if x.strip()]
    if not bucket_lengths:
        raise ValueError("--bucket-lengths must contain at least one integer bucket length")

    # Prepare prompts
    prompts = []

    if args.prompt:
        # Use a single prompt (batch_size=1) for standalone debugging
        prompts = [args.prompt]
    elif args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                prompts = data
            elif isinstance(data, dict) and "prompts" in data:
                prompts = data["prompts"]
            else:
                raise ValueError("Invalid prompts file format. Expected list or dict with 'prompts' key.")
    else:
        # Default test prompts
        prompts = [
            "User: I'm looking for action movies from the 90s. Do you have any recommendations?",
            "User: Can you suggest some romantic comedy movies released in the last 5 years?",
        ]
        print("[Warning] No prompt provided, using default test prompts.")

    print(f"\n[Input] Loaded {len(prompts)} prompt(s)")


    generator = TreeAttentionGenerator(
        model_path=args.model,
        batch_size=len(prompts),
        beam_width=args.beam_width,
        max_tokens=args.max_tokens,
        bucket_lengths=bucket_lengths,
        model_dtype=args.dtype,
        sid_restricted_decode=args.sid_restricted_decode,
    )

    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
    profiler = get_profiler(trace_save_dir=args.profile_output_dir)
    with profiler:
        profiled_sequences, profiled_scores, _ = generator.generate(
            prompts=prompts,
            enable_thinking=False,
            print_results=False,
        )
        profiler.step()
    if args.print_top_5:
        generator.print_top_beams(profiled_sequences, profiled_scores)
    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
    generator.generate(prompts=prompts, enable_thinking=False, print_results=False)
