"""PyTorch module accelerator for CorridorKey 2.0 on AMD XDNA2 (NPU2).

Replaces compute-heavy linear, SwiGLU, RMSNorm, depthwise 7x7 conv,
full-spatial/full-3D attention, Conv1x1, and Depatchify modules in-place
with NPU2 ATB-GEMM, NPU2 FlashAttention v4, and AVX-512 C++ fused modules.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import blocks as _blocks
from .blocks import (
    AdaLNZero,
    Depatchify,
    DepthwiseSwiGLU2D,
    Downsample4,
    FullAttention3D,
    FullSpatialAttention2D,
    FusionLinSwiglu,
    PatchifyConv,
    QKVDepthwiseSpatial,
    RMSNorm,
    SwiGLU,
    SwinAttention2D,
    SwinAttention3D,
    Upsample4ICNR,
)
from .npu_backend import NpuRuntime, get_npu_runtime


# ---------------------------------------------------------------------------
# Accelerated drop-in PyTorch modules
# ---------------------------------------------------------------------------

class NpuLinear(nn.Module):
    """Drop-in replacement for nn.Linear backed by persistent NPU2 BFP16 ATB weights."""

    def __init__(self, linear: nn.Linear, rt: NpuRuntime, min_tokens_npu: int = 128):
        super().__init__()
        self.rt = rt
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.min_tokens_npu = int(min_tokens_npu)
        self.b_view, self.K, self.N, self.K_pad, self.N_pad = rt.pack_linear_weight(
            linear.weight
        )
        if linear.bias is not None:
            self.register_buffer(
                "bias_f32",
                linear.bias.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                persistent=False,
            )
        else:
            self.bias_f32 = None
        # Keep small CPU fallback only if a layer might ever see tiny M < min_tokens_npu
        self._cpu_weight = None
        self._orig_weight_ref = linear.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.numel() // self.in_features
        if M < self.min_tokens_npu:
            w = self._orig_weight_ref.to(dtype=x.dtype)
            b = self.bias_f32.to(dtype=x.dtype) if self.bias_f32 is not None else None
            return F.linear(x, w, b)
        return self.rt.gemm(
            x, self.b_view, self.K, self.N, self.K_pad, self.N_pad, self.bias_f32,
        )


class NpuSwiGLU(nn.Module):
    """Fused SwiGLU on NPU2: single [w_gate | w_up] GEMM -> AVX-512 silu*up directly into A_dev -> w_down."""

    def __init__(self, swiglu: SwiGLU, rt: NpuRuntime):
        super().__init__()
        assert swiglu.dw is None
        self.rt = rt
        self.dim = int(swiglu.w_gate.in_features)
        self.hidden = int(swiglu.hidden)
        self.out_dim = int(swiglu.w_down.out_features)

        w_gu = torch.cat(
            [swiglu.w_gate.weight.detach(), swiglu.w_up.weight.detach()], dim=0
        )
        self.b_gu, self.K, _, self.K_pad, self.N_gu_pad = rt.pack_linear_weight(w_gu)
        self.b_down, self.H, self.N_out, self.H_pad, self.N_down_pad = rt.pack_linear_weight(
            swiglu.w_down.weight
        )

        self.bias_g = (
            swiglu.w_gate.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if swiglu.w_gate.bias is not None else None
        )
        self.bias_u = (
            swiglu.w_up.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if swiglu.w_up.bias is not None else None
        )
        self.bias_down = (
            swiglu.w_down.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if swiglu.w_down.bias is not None else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rt.swiglu_mlp(
            x,
            self.b_gu, self.bias_g, self.bias_u,
            self.b_down, self.bias_down,
            self.K, self.H, self.N_out,
            self.K_pad, self.N_gu_pad, self.H_pad, self.N_down_pad,
        )


class NpuFusionLinSwiglu(nn.Module):
    """Accelerated FusionLinSwiglu: NPU shortcut + AVX-512 RMSNorm + fused NPU SwiGLU."""

    def __init__(self, mod: FusionLinSwiglu, rt: NpuRuntime):
        super().__init__()
        self.rt = rt
        self.in_dim = int(mod.in_dim)
        self.out_dim = int(mod.out_dim)
        self.hidden = int(mod.hidden)

        self.shortcut = NpuLinear(mod.linear_shortcut, rt)
        self.norm = NpuRMSNorm(mod.norm, rt)

        w_gu = torch.cat([mod.w_gate.weight.detach(), mod.w_up.weight.detach()], dim=0)
        self.b_gu, self.K, _, self.K_pad, self.N_gu_pad = rt.pack_linear_weight(w_gu)
        self.b_down, self.H, self.N_out, self.H_pad, self.N_down_pad = rt.pack_linear_weight(
            mod.w_down.weight
        )
        self.bias_g = (
            mod.w_gate.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if mod.w_gate.bias is not None else None
        )
        self.bias_u = (
            mod.w_up.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if mod.w_up.bias is not None else None
        )
        self.bias_down = (
            mod.w_down.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if mod.w_down.bias is not None else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        h = self.norm(x)
        nonlinear = self.rt.swiglu_mlp(
            h,
            self.b_gu, self.bias_g, self.bias_u,
            self.b_down, self.bias_down,
            self.K, self.H, self.N_out,
            self.K_pad, self.N_gu_pad, self.H_pad, self.N_down_pad,
        )
        return shortcut + nonlinear


class NpuRMSNorm(nn.Module):
    """AVX-512 + OpenMP fused RMSNorm for BF16 tensors."""

    def __init__(self, norm: RMSNorm, rt: NpuRuntime):
        super().__init__()
        self.rt = rt
        self.eps = float(norm.eps)
        self.normalized_shape = norm.normalized_shape
        self.register_buffer(
            "weight_f32",
            norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rt.rmsnorm(x, self.weight_f32, self.eps)


class NpuDepthwiseSwiGLU2D(nn.Module):
    """Fused NHWC RMSNorm + dual 7x7 depthwise conv + SwiGLU + gamma (zero NCHW permutes)."""

    def __init__(self, mod: DepthwiseSwiGLU2D, rt: NpuRuntime):
        super().__init__()
        assert mod.kernel_size == 7
        self.rt = rt
        self.dim = int(mod.dim)
        self.norm_eps = float(mod.norm.eps)
        C = self.dim
        self.register_buffer(
            "norm_w",
            mod.norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "w_val_kc",
            mod.value.weight.detach().to(device="cpu", dtype=torch.float32).view(C, 49).T.contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "b_val",
            (mod.value.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
             if mod.value.bias is not None else torch.zeros(C, dtype=torch.float32)),
            persistent=False,
        )
        self.register_buffer(
            "w_gate_kc",
            mod.gate.weight.detach().to(device="cpu", dtype=torch.float32).view(C, 49).T.contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "b_gate",
            (mod.gate.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
             if mod.gate.bias is not None else torch.zeros(C, dtype=torch.float32)),
            persistent=False,
        )
        self.register_buffer(
            "gamma",
            mod.gamma.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        return self.rt.dwconv7x7_swiglu(
            x, self.norm_w, self.norm_eps,
            self.w_val_kc, self.b_val,
            self.w_gate_kc, self.b_gate,
            self.gamma, add_residual=False,
        )


class NpuQKVDepthwiseSpatial(nn.Module):
    """Fused NHWC 7x7 depthwise conv for QKVDepthwiseSpatial (zero NCHW permutes)."""

    def __init__(self, mod: QKVDepthwiseSpatial, rt: NpuRuntime):
        super().__init__()
        assert mod.kernel_size == 7
        self.rt = rt
        self.dim = int(mod.dim)
        C3 = 3 * self.dim
        self.register_buffer(
            "w_kc",
            mod.dw.weight.detach().to(device="cpu", dtype=torch.float32).view(C3, 49).T.contiguous(),
            persistent=False,
        )
        self.bias_f32 = (
            mod.dw.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if mod.dw.bias is not None else None
        )

    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        if qkv.dtype != torch.bfloat16:
            qkv = qkv.to(torch.bfloat16)
        return self.rt.dwconv7x7(qkv, self.w_kc, self.bias_f32)


class NpuFullSpatialAttention2D(nn.Module):
    """Full-spatial attention accelerated with NPU ATB QKV/Proj + AVX-512 split/norm/RoPE + NPU FlashAttention v4."""

    def __init__(self, mod: FullSpatialAttention2D, rt: NpuRuntime):
        super().__init__()
        self.rt = rt
        self.dim = int(mod.dim)
        self.num_heads = int(mod.num_heads)
        self.head_dim = int(mod.head_dim)
        self.qk_norm = bool(mod.qk_norm)
        self.qkv_linear = NpuLinear(mod.qkv.qkv, rt)
        self.qkv_dw = (
            NpuQKVDepthwiseSpatial(mod.qkv_dw, rt) if mod.qkv_dw is not None else None
        )
        self.attn_gate = mod.attn_gate
        self.q_norm_w = (
            mod.q_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.k_norm_w = (
            mod.k_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.norm_eps = float(mod.q_norm.eps) if self.qk_norm else 1e-6
        self.proj = NpuLinear(mod.proj, rt)
        self.rope = mod.rope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, W, C = x.shape
        N = H * W
        BT = B * T
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        y = self.qkv_linear(x)
        if self.qkv_dw is not None:
            y = self.qkv_dw(y)
        y = y.reshape(BT, N, 3 * C)
        cos, sin = self.rope.get_cos_sin(H, W, device=x.device)
        q, k, v = self.rt.qkv_split_norm_rope(
            y, self.num_heads, self.head_dim,
            self.q_norm_w, self.k_norm_w, self.norm_eps, cos, sin,
        )
        del y
        attn = self.rt.flash_attention(q, k, v)
        del q, k, v
        gate_tokens = x.reshape(BT, N, C)
        attn = self.attn_gate(gate_tokens, attn)
        attn = attn.transpose(1, 2).reshape(BT, N, C)
        attn = self.proj(attn)
        return attn.reshape(B, T, H, W, C)


class NpuFullAttention3D(nn.Module):
    """Full 3D attention (/64 body) accelerated with NPU ATB QKV/Proj + AVX-512 split/norm/RoPE + NPU FlashAttention v4."""

    def __init__(self, mod: FullAttention3D, rt: NpuRuntime):
        super().__init__()
        self.rt = rt
        self.dim = int(mod.dim)
        self.num_heads = int(mod.num_heads)
        self.head_dim = int(mod.head_dim)
        self.qk_norm = bool(mod.qk_norm)
        self.qkv_linear = NpuLinear(mod.qkv.qkv, rt)
        self.qkv_dw = (
            NpuQKVDepthwiseSpatial(mod.qkv_dw, rt) if mod.qkv_dw is not None else None
        )
        self.attn_gate = mod.attn_gate
        self.q_norm_w = (
            mod.q_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.k_norm_w = (
            mod.k_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.norm_eps = float(mod.q_norm.eps) if self.qk_norm else 1e-6
        self.proj = NpuLinear(mod.proj, rt)
        self.rope = mod.rope

    def forward(self, x: torch.Tensor, t_stride: float = 1.0) -> torch.Tensor:
        B, T, H, W, C = x.shape
        N = T * H * W
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        y = self.qkv_linear(x)
        if self.qkv_dw is not None:
            y = self.qkv_dw(y)
        y = y.reshape(B, N, 3 * C)
        cos, sin = self.rope.get_cos_sin(T, H, W, device=x.device, t_stride=t_stride)
        q, k, v = self.rt.qkv_split_norm_rope(
            y, self.num_heads, self.head_dim,
            self.q_norm_w, self.k_norm_w, self.norm_eps, cos, sin,
        )
        del y
        attn = self.rt.flash_attention(q, k, v)
        del q, k, v
        gate_tokens = x.reshape(B, N, C)
        attn = self.attn_gate(gate_tokens, attn)
        attn = attn.transpose(1, 2).reshape(B, N, C)
        attn = self.proj(attn)
        return attn.reshape(B, T, H, W, C)


class NpuConv2d(nn.Module):
    """Drop-in replacement for Conv2d(k, stride, pad, groups=1) via AVX-512 im2col + NPU2 ATB GEMM.
    Automatically splits K > 16384 along input channels so Downsample4 (K=32768) runs on NPU2 too."""

    MAX_K_SLICE = 8192

    def __init__(self, conv: nn.Conv2d, rt: NpuRuntime):
        super().__init__()
        assert conv.groups == 1
        assert conv.kernel_size[0] == conv.kernel_size[1]
        assert conv.stride[0] == conv.stride[1]
        assert conv.padding[0] == conv.padding[1]
        assert conv.dilation == (1, 1)
        self.rt = rt
        self.in_channels = int(conv.in_channels)
        self.out_channels = int(conv.out_channels)
        self.k = int(conv.kernel_size[0])
        self.stride = int(conv.stride[0])
        self.pad = int(conv.padding[0])
        self.bias_f32 = (
            conv.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if conv.bias is not None else None
        )
        kk = self.k * self.k
        total_k = self.in_channels * kk
        if total_k <= self.MAX_K_SLICE:
            w = conv.weight.detach().reshape(self.out_channels, total_k)
            self.b_view, self.K, self.N, self.K_pad, self.N_pad = rt.pack_linear_weight(w)
            self.slices = None
        else:
            c_per_slice = max(1, self.MAX_K_SLICE // kk)
            # Align c_per_slice so c_per_slice * kk is divisible by 128 when possible
            w_4d = conv.weight.detach()
            self.slices = []
            self.N_pad = None
            for c0 in range(0, self.in_channels, c_per_slice):
                cc = min(c_per_slice, self.in_channels - c0)
                w_sl = w_4d[:, c0:c0 + cc, :, :].reshape(self.out_channels, cc * kk).contiguous()
                b_view, _, _, K_pad, N_pad = rt.pack_linear_weight(w_sl)
                self.N_pad = N_pad
                self.slices.append((c0, cc, b_view, K_pad))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.slices is None:
            return self.rt.conv2d_npu(
                x, self.b_view, self.bias_f32,
                self.in_channels, self.out_channels, self.k, self.stride, self.pad,
                self.K_pad, self.N_pad,
            )
        return self.rt.conv2d_npu_ksplit(
            x, self.slices, self.bias_f32,
            self.in_channels, self.out_channels, self.k, self.stride, self.pad,
            self.N_pad,
        )


def _fast_sdpa_region_groups_f32(
    rt: NpuRuntime,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_windows: int,
    full_idx: tuple[int, ...],
    groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
) -> torch.Tensor:
    if num_windows <= 0:
        return _ORIG_SDPA(q, k, v, dropout_p=0.0, is_causal=False)
    batch_windows = q.shape[0] // num_windows

    def _batched_windows(base: tuple[int, ...]) -> torch.Tensor:
        idx = torch.tensor(base, dtype=torch.long)
        if batch_windows == 1 or idx.numel() == 0:
            return idx
        offsets = torch.arange(batch_windows, dtype=torch.long) * num_windows
        return (idx.unsqueeze(0) + offsets.unsqueeze(1)).reshape(-1)

    out = torch.zeros_like(q)
    if full_idx:
        win_idx = _batched_windows(full_idx)
        qf = rt.gather_rows_f32(q, win_idx)
        kf = rt.gather_rows_f32(k, win_idx)
        vf = rt.gather_rows_f32(v, win_idx)
        af = _ORIG_SDPA(qf, kf, vf, dropout_p=0.0, is_causal=False)
        rt.scatter_rows_f32(af, out, win_idx)

    if groups:
        for token_tuple, win_tuple in groups:
            win_idx = _batched_windows(win_tuple)
            token_idx = torch.tensor(token_tuple, dtype=torch.long)
            qg = rt.gather_win_tok_f32(q, win_idx, token_idx)
            kg = rt.gather_win_tok_f32(k, win_idx, token_idx)
            vg = rt.gather_win_tok_f32(v, win_idx, token_idx)
            attn = _ORIG_SDPA(qg, kg, vg, dropout_p=0.0, is_causal=False)
            rt.scatter_win_tok_f32(attn, out, win_idx, token_idx)
    return out


class NpuSwinAttention2D(nn.Module):
    """Fused SwinAttention2D: NPU QKV + AVX-512 1-pass window/norm/RoPE->FP32 + fast FP32 SDPA + AVX-512 gate/unpartition + NPU proj."""

    def __init__(self, mod: SwinAttention2D, rt: NpuRuntime):
        super().__init__()
        self.rt = rt
        self.dim = int(mod.dim)
        self.num_heads = int(mod.num_heads)
        self.window_size = int(mod.window_size)
        self.head_dim = int(mod.head_dim)
        self.qk_norm = bool(mod.qk_norm)
        self.qkv_linear = NpuLinear(mod.qkv.qkv, rt)
        self.qkv_dw = (
            NpuQKVDepthwiseSpatial(mod.qkv_dw, rt) if mod.qkv_dw is not None else None
        )
        self.gate_weight_bf16 = mod.attn_gate.proj.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        self.q_norm_w = (
            mod.q_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.k_norm_w = (
            mod.k_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.norm_eps = float(mod.q_norm.eps) if self.qk_norm else 1e-6
        self.proj = NpuLinear(mod.proj, rt)
        self.rope = mod.rope

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        region_groups=None,
        region_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, W, C = x.shape
        w = self.window_size
        pad_h = (-H) % w
        pad_w = (-W) % w
        has_pad = pad_h != 0 or pad_w != 0
        Hp, Wp = H + pad_h, W + pad_w
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)

        y = self.qkv_linear(x)
        if self.qkv_dw is not None:
            y = self.qkv_dw(y)

        cos, sin = self.rope.get_cos_sin(w, w, device=x.device)
        q, k, v = self.rt.swin3d_qkv_window_norm_rope_f32(
            y.unsqueeze(1), Hp, Wp, w, self.num_heads, self.head_dim,
            self.q_norm_w, self.k_norm_w, self.norm_eps, cos, sin,
        )
        del y

        if region_groups is not None:
            attn = _fast_sdpa_region_groups_f32(self.rt, q, k, v, *region_groups)
        elif attn_mask is not None:
            nW = int(attn_mask.shape[0])
            B_eff = q.shape[0] // nW
            N = w * w
            attn = _ORIG_SDPA(
                q.view(B_eff, nW, self.num_heads, N, self.head_dim),
                k.view(B_eff, nW, self.num_heads, N, self.head_dim),
                v.view(B_eff, nW, self.num_heads, N, self.head_dim),
                attn_mask=attn_mask.unsqueeze(0).unsqueeze(2),
                dropout_p=0.0, is_causal=False,
            ).reshape(q.shape[0], self.num_heads, N, self.head_dim)
        elif region_ids is not None:
            attn = _blocks._sdpa_with_region_ids(q, k, v, region_ids)
        elif has_pad:
            nH_w, nW_w = Hp // w, Wp // w
            N = w * w
            real = torch.zeros(Hp, Wp, dtype=torch.bool)
            real[:H, :W] = True
            real = real.view(nH_w, w, nW_w, w).permute(0, 2, 1, 3).contiguous()
            per_win_mask = real.view(nH_w * nW_w, N)
            mask = per_win_mask.unsqueeze(0).expand(B, -1, -1).reshape(q.shape[0], 1, 1, N)
            attn = _ORIG_SDPA(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        else:
            attn = _ORIG_SDPA(q, k, v, dropout_p=0.0, is_causal=False)
        del q, k, v

        gate_sig = torch.sigmoid(F.linear(x, self.gate_weight_bf16).float())
        unpart = self.rt.swin3d_gate_unpartition_bf16(
            attn, gate_sig.unsqueeze(1), B, 1, H, W, Hp, Wp, w, self.num_heads, self.head_dim,
        ).squeeze(1)
        del attn, gate_sig
        return self.proj(unpart)


class NpuSwinAttention3D(nn.Module):
    """Fused SwinAttention3D: NPU QKV + AVX-512 1-pass window/norm/RoPE->FP32 + fast FP32 SDPA + AVX-512 gate/unpartition + NPU proj."""

    def __init__(self, mod: SwinAttention3D, rt: NpuRuntime):
        super().__init__()
        self.rt = rt
        self.dim = int(mod.dim)
        self.num_heads = int(mod.num_heads)
        self.window_H = int(mod.window_H)
        self.window_W = int(mod.window_W)
        assert self.window_H == self.window_W
        self.head_dim = int(mod.head_dim)
        self.qk_norm = bool(mod.qk_norm)
        self.qkv_linear = NpuLinear(mod.qkv.qkv, rt)
        self.qkv_dw = (
            NpuQKVDepthwiseSpatial(mod.qkv_dw, rt) if mod.qkv_dw is not None else None
        )
        self.gate_weight_bf16 = mod.attn_gate.proj.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        self.q_norm_w = (
            mod.q_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.k_norm_w = (
            mod.k_norm.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if self.qk_norm else None
        )
        self.norm_eps = float(mod.q_norm.eps) if self.qk_norm else 1e-6
        self.proj = NpuLinear(mod.proj, rt)
        self.rope = mod.rope

    def forward(
        self,
        x: torch.Tensor,
        t_stride: float = 1.0,
        region_groups=None,
        region_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, H, W, C = x.shape
        w = self.window_H
        pad_h = (-H) % w
        pad_w = (-W) % w
        has_pad = pad_h != 0 or pad_w != 0
        Hp, Wp = H + pad_h, W + pad_w
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)

        y = self.qkv_linear(x)
        if self.qkv_dw is not None:
            y = self.qkv_dw(y)

        cos, sin = self.rope.get_cos_sin(T, w, w, device=x.device, t_stride=t_stride)
        q, k, v = self.rt.swin3d_qkv_window_norm_rope_f32(
            y, Hp, Wp, w, self.num_heads, self.head_dim,
            self.q_norm_w, self.k_norm_w, self.norm_eps, cos, sin,
        )
        del y

        if region_groups is not None:
            attn = _fast_sdpa_region_groups_f32(self.rt, q, k, v, *region_groups)
        elif region_ids is not None:
            attn = _blocks._sdpa_with_region_ids(q, k, v, region_ids)
        elif has_pad:
            nH_w, nW_w = Hp // w, Wp // w
            N = T * w * w
            real = torch.zeros(Hp, Wp, dtype=torch.bool)
            real[:H, :W] = True
            real = real.view(nH_w, w, nW_w, w).permute(0, 2, 1, 3).contiguous()
            per_win_hw = real.view(nH_w * nW_w, w * w)
            per_win_mask = per_win_hw.unsqueeze(1).expand(-1, T, -1).reshape(nH_w * nW_w, N)
            mask = per_win_mask.unsqueeze(0).expand(B, -1, -1).reshape(q.shape[0], 1, 1, N)
            attn = _ORIG_SDPA(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        else:
            attn = _ORIG_SDPA(q, k, v, dropout_p=0.0, is_causal=False)
        del q, k, v

        gate_sig = torch.sigmoid(F.linear(x, self.gate_weight_bf16).float())
        unpart = self.rt.swin3d_gate_unpartition_bf16(
            attn, gate_sig, B, T, H, W, Hp, Wp, w, self.num_heads, self.head_dim,
        )
        del attn, gate_sig
        return self.proj(unpart)


class NpuConv1x1(nn.Module):
    """Drop-in replacement for Conv2d(k=1, s=1, p=0) using NPU2 ATB GEMM."""

    def __init__(self, conv: nn.Conv2d, rt: NpuRuntime):
        super().__init__()
        assert conv.kernel_size == (1, 1) and conv.stride == (1, 1) and conv.padding == (0, 0)
        assert conv.groups == 1
        self.rt = rt
        self.in_channels = int(conv.in_channels)
        self.out_channels = int(conv.out_channels)
        w = conv.weight.detach().reshape(self.out_channels, self.in_channels)
        self.b_view, self.K, self.N, self.K_pad, self.N_pad = rt.pack_linear_weight(w)
        self.bias_f32 = (
            conv.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if conv.bias is not None else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_nhwc = x.permute(0, 2, 3, 1).contiguous()
        y_nhwc = self.rt.gemm(
            x_nhwc, self.b_view, self.K, self.N, self.K_pad, self.N_pad, self.bias_f32,
        )
        return y_nhwc.permute(0, 3, 1, 2).contiguous()


class NpuDepatchify(nn.Module):
    """Accelerates overlap Depatchify (ConvTranspose2d) via NPU ATB GEMM + AVX-512 overlap-add."""

    def __init__(self, mod: Depatchify, rt: NpuRuntime):
        super().__init__()
        assert mod.overlap_mult > 1 and mod.deconv is not None
        self.rt = rt
        self.r = int(mod.r)
        self.out_channels = int(mod.out_channels)
        self.in_dim = int(mod.in_dim)
        self.k = int(mod.overlap_mult * mod.r)
        # deconv.weight has shape (in_dim, out_channels, k, k) -> transpose to (out_channels*k*k, in_dim)
        w_nk = mod.deconv.weight.detach().reshape(self.in_dim, self.out_channels * self.k * self.k).T.contiguous()
        self.b_view, self.K, self.N, self.K_pad, self.N_pad = rt.pack_linear_weight(w_nk)
        self.bias_f32 = (
            mod.deconv.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if mod.deconv.bias is not None else None
        )
        self.fourier = mod.fourier

    def forward(self, x_tokens_2d: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x_tokens_2d.shape
        x_nhwc = x_tokens_2d.permute(0, 2, 3, 1).contiguous()
        if x_nhwc.dtype != torch.bfloat16:
            x_nhwc = x_nhwc.to(torch.bfloat16)
        patches = self.rt.gemm(
            x_nhwc, self.b_view, self.K, self.N, self.K_pad, self.N_pad, None,
        )
        out = self.rt.depatchify_overlap_add(
            patches, self.bias_f32, B, H, W, self.out_channels, self.r, self.k,
        )
        if self.fourier is not None:
            out = out + self.fourier(x_tokens_2d).float()
        return out


# ---------------------------------------------------------------------------
# SDPA context manager: routes large unmasked SDPA to NPU2 FlashAttention v4
# and upgrades small BF16 CPU SDPA (Swin/CSwin) to fast AVX-512 FP32 SDPA!
# ---------------------------------------------------------------------------

_ORIG_SDPA = F.scaled_dot_product_attention
_ORIG_APPLY_ROTARY = _blocks.apply_rotary


@contextlib.contextmanager
def npu_sdpa_dispatch(rt: NpuRuntime, min_npu_seq: int = 1024):
    """Context manager intercepting F.scaled_dot_product_attention and apply_rotary for NPU2 + AVX-512."""
    def _fast_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        if (
            attn_mask is None
            and not is_causal
            and dropout_p == 0.0
            and scale is None
            and not kwargs.get("enable_gqa", False)
            and query.dim() == 4
            and query.device.type == "cpu"
            and query.shape[2] >= min_npu_seq
            and key.shape[2] >= min_npu_seq
            and query.shape[3] <= 96
        ):
            return rt.flash_attention(query, key, value)
        # PyTorch CPU FlashAttention is ~1.55x faster in FP32 than BF16 on Zen 5 AVX-512!
        if query.device.type == "cpu" and query.dtype == torch.bfloat16:
            m = attn_mask
            if m is not None and m.is_floating_point() and m.dtype != torch.float32:
                m = m.float()
            out = _ORIG_SDPA(
                query.float(), key.float(), value.float(),
                attn_mask=m, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs,
            )
            return out.to(torch.bfloat16)
        return _ORIG_SDPA(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs,
        )

    def _fast_apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cpu" and x.dtype == torch.bfloat16 and cos.dim() == 2:
            return rt.rope_bf16(x, cos, sin)
        return _ORIG_APPLY_ROTARY(x, cos, sin)

    prev_sdpa = F.scaled_dot_product_attention
    prev_rope = _blocks.apply_rotary
    F.scaled_dot_product_attention = _fast_sdpa
    _blocks.apply_rotary = _fast_apply_rotary
    try:
        yield
    finally:
        F.scaled_dot_product_attention = prev_sdpa
        _blocks.apply_rotary = prev_rope


# ---------------------------------------------------------------------------
# Recursive model rewriter
# ---------------------------------------------------------------------------

def _replace_modules(
    module: nn.Module,
    rt: NpuRuntime,
    *,
    is_foundation: bool = False,
    skip_adaln: bool = True,
):
    for name, child in list(module.named_children()):
        if skip_adaln and isinstance(child, AdaLNZero):
            continue

        if isinstance(child, FullSpatialAttention2D):
            setattr(module, name, NpuFullSpatialAttention2D(child, rt))
            continue

        if isinstance(child, FullAttention3D):
            setattr(module, name, NpuFullAttention3D(child, rt))
            continue

        if isinstance(child, SwinAttention2D):
            setattr(module, name, NpuSwinAttention2D(child, rt))
            continue

        if isinstance(child, SwinAttention3D) and child.window_H == child.window_W:
            setattr(module, name, NpuSwinAttention3D(child, rt))
            continue

        if isinstance(child, PatchifyConv) and isinstance(child.conv, nn.Conv2d):
            child.conv = NpuConv2d(child.conv, rt)
            continue

        if isinstance(child, Downsample4) and isinstance(child.conv, nn.Conv2d):
            child.conv = NpuConv2d(child.conv, rt)
            _replace_modules(child, rt, is_foundation=is_foundation)
            continue

        if isinstance(child, SwiGLU) and child.dw is None and child.w_gate.in_features >= 256:
            setattr(module, name, NpuSwiGLU(child, rt))
            continue

        if isinstance(child, FusionLinSwiglu):
            setattr(module, name, NpuFusionLinSwiglu(child, rt))
            continue

        if isinstance(child, DepthwiseSwiGLU2D) and child.kernel_size == 7:
            setattr(module, name, NpuDepthwiseSwiGLU2D(child, rt))
            continue

        if isinstance(child, QKVDepthwiseSpatial) and child.kernel_size == 7:
            setattr(module, name, NpuQKVDepthwiseSpatial(child, rt))
            continue

        if isinstance(child, RMSNorm) and not is_foundation:
            setattr(module, name, NpuRMSNorm(child, rt))
            continue

        if isinstance(child, Depatchify) and child.overlap_mult > 1 and child.deconv is not None:
            setattr(module, name, NpuDepatchify(child, rt))
            continue

        if isinstance(child, Upsample4ICNR):
            child.proj = NpuConv1x1(child.proj, rt)
            if isinstance(child.smooth, nn.Conv2d):
                child.smooth = NpuConv2d(child.smooth, rt)
            _replace_modules(child, rt, is_foundation=is_foundation)
            continue

        if isinstance(child, nn.Linear):
            if child.in_features >= 128 and child.out_features >= 128:
                setattr(module, name, NpuLinear(child, rt))
            continue

        _replace_modules(child, rt, is_foundation=is_foundation)


def accelerate_model_for_npu(model, *, warmup: bool = True) -> NpuRuntime:
    """Convert a loaded CPU CorridorKeyV3 model into an NPU2 + AVX-512 accelerated model."""
    # Use all physical cores (Zen 5 16C/32T -> 16 threads avoids HT contention on AVX-512)
    n_cores = os.cpu_count() or 16
    phys_threads = max(1, n_cores // 2) if n_cores >= 16 else n_cores
    torch.set_num_threads(phys_threads)

    rt = get_npu_runtime()
    model.eval()

    # Skip unused /64 supervision bottleneck head at inference time
    if hasattr(model, "stage1") and hasattr(model.stage1, "bottleneck_head_stride"):
        model.stage1.bottleneck_head_stride = None

    # Keep Stage1 & Stage2 non-NPU ops in BF16 (patchify, smooth convs, head gates, etc.)
    if hasattr(model, "stage1"):
        model.stage1.to(dtype=torch.bfloat16)
        _replace_modules(model.stage1, rt, is_foundation=False)
    if hasattr(model, "stage2"):
        model.stage2.to(dtype=torch.bfloat16)
        _replace_modules(model.stage2, rt, is_foundation=False)

    # Keep Foundations (C-RADIO, MoGe, RVM) in FP32 for LayerNorm/PatchEmbed compatibility,
    # while offloading all Linear layers to NPU2 ATB GEMM (via AVX-512 FP32<->BF16 bridges)
    # and large ViT attentions to NPU2 FlashAttention v4!
    if hasattr(model, "foundations"):
        _replace_modules(model.foundations, rt, is_foundation=True)

    if warmup:
        rt.warmup(attn_dims=(64, 80, 96))

    print(
        f"[NPU2] Accelerated CorridorKeyV3: packed {rt.stats['weights_packed']} weight matrices "
        f"({rt.stats['weights_bytes'] / (1024**2):.1f} MiB across {rt._b_alloc.num_slabs} XRT slabs), "
        f"CPU threads={phys_threads}",
        flush=True,
    )
    return rt
