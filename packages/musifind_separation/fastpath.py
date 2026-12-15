"""Exact speed-ups for BS-RoFormer SW inference (audio-separator's bs_roformer.BSRoformer).

Measured on a 4-core Xeon, one 9.3 s chunk, 4 threads (Dec 15 2026, bench in README "Speed"):
fp32 16.8 s -> 13.3 s (1.26x). Output agrees with the unpatched model to 100-122 dB per stem
(floating-point rounding only), so separation quality is unchanged.

  * fold_rmsnorm: RMSNorm's learned gain is folded into the Linear that follows it.
  * fuse_attention: q, k, v and the per-head gates come from one Linear; rotary position
    embedding is one complex multiply on q and k together.
  * fuse_residual: the attention output projection and its residual add are one addmm.

Inference only (weights are changed in place; do not train the patched model).
apply() is idempotent and is used on the CPU only; GPUs keep the library code path.
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn


class _PlainNorm(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1)


def _fold(norm, linears):
    g = norm.gamma.detach() * norm.scale
    for lin in linears:
        lin.weight.data = lin.weight.data * g[None, :]


def fold_rmsnorm(m):
    from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as br
    for mod in list(m.modules()):
        if isinstance(mod, br.Attention) and isinstance(mod.norm, br.RMSNorm):
            _fold(mod.norm, [mod.to_qkv, mod.to_gates])
            mod.norm = _PlainNorm()
        elif isinstance(mod, br.FeedForward) and isinstance(mod.net[0], br.RMSNorm):
            _fold(mod.net[0], [mod.net[1]])
            mod.net[0] = _PlainNorm()
        elif isinstance(mod, br.BandSplit):
            for seq in mod.to_features:
                if isinstance(seq[0], br.RMSNorm):
                    _fold(seq[0], [seq[1]])
                    seq[0] = _PlainNorm()
    if isinstance(m.final_norm, br.RMSNorm):
        firsts = [mlp[0][0] for me in m.mask_estimators for mlp in me.to_freqs]
        _fold(m.final_norm, firsts)
        m.final_norm = _PlainNorm()
    return m


_rot_tabs: dict = {}


def _rot_tables(rot, n, device):
    from audio_separator.separator.uvr_lib_v5.roformer.rotary import _float32_frequencies
    key = (id(rot), n, str(device))
    t = _rot_tabs.get(key)
    if t is None:
        f = _float32_frequencies(rot, seq_len=n, device=device)
        th = f[..., 0::2]
        t = torch.polar(torch.ones_like(th), th)
        if len(_rot_tabs) > 64:
            _rot_tabs.clear()
        _rot_tabs[key] = t
    return t


def _attn_core(self, x):
    b, n, _ = x.shape
    h, d = self.heads, self._dh
    x = self.norm(x)
    y = self.to_qkvg(x)  # b n (3hd + h)
    qkv = y[..., :3 * h * d].unflatten(-1, (3, h, d)).permute(2, 0, 3, 1, 4)  # 3 b h n d
    if self.rotary_embed is not None:
        c = _rot_tables(self.rotary_embed, n, x.device)
        qk = qkv[:2].float().unflatten(-1, (-1, 2)).contiguous()
        qk = torch.view_as_real(torch.view_as_complex(qk) * c).flatten(-2).to(qkv.dtype)
        q, k = qk[0], qk[1]
    else:
        q, k = qkv[0], qkv[1]
    out = F.scaled_dot_product_attention(q, k, qkv[2])
    g = y[..., 3 * h * d:].sigmoid().transpose(1, 2).unsqueeze(-1)  # b h n 1
    return (out * g).transpose(1, 2).reshape(b, n, h * d)


def _attn_forward(self, x):
    return self.to_out(self._core(x))


def fuse_attention(m):
    from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as br
    for mod in m.modules():
        if isinstance(mod, br.Attention) and not hasattr(mod, "to_qkvg"):
            rot = mod.rotary_embed
            if rot is not None and (rot.learned_freq or rot.default_seq_dim != -2):
                continue
            dim_inner = mod.to_qkv.weight.shape[0] // 3
            mod._dh = dim_inner // mod.heads
            if rot is not None and rot.freqs.numel() * 2 != mod._dh:
                continue  # partial-dimension rotary: keep the library path
            lin = nn.Linear(mod.to_qkv.in_features, dim_inner * 3 + mod.heads, bias=True)
            lin.weight.data = torch.cat([mod.to_qkv.weight.data, mod.to_gates.weight.data], 0)
            lin.bias.data = torch.cat([torch.zeros(dim_inner * 3), mod.to_gates.bias.data], 0)
            mod.to_qkvg = lin
            mod._core = types.MethodType(_attn_core, mod)
            mod.forward = types.MethodType(_attn_forward, mod)
    return m


def _transformer_forward(self, x):
    for attn, ff in self.layers:
        a = attn._core(x)  # attention output before its projection
        x = torch.addmm(x.reshape(-1, x.shape[-1]), a.reshape(-1, a.shape[-1]),
                        attn.to_out[0].weight.t()).view(x.shape)
        x = ff(x) + x
    return self.norm(x)


def fuse_residual(m):
    from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as br
    for mod in m.modules():
        if isinstance(mod, br.Transformer) and all(hasattr(a, "_core") for a, _ in mod.layers) \
                and all(len(a.to_out) == 2 and a.to_out[0].bias is None for a, _ in mod.layers):
            mod.forward = types.MethodType(_transformer_forward, mod)
    return m


def apply(model) -> bool:
    """Patch a loaded BSRoformer in place (once). Returns True if patched."""
    if getattr(model, "_musifind_fastpath", False):
        return True
    from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as br
    if not isinstance(model, br.BSRoformer):
        return False
    fold_rmsnorm(model)
    fuse_attention(model)
    fuse_residual(model)
    model._musifind_fastpath = True
    return True
