"""SALAD's skeleto-temporal skip transformer with HyperLoRA-modulated FiLM layers.

Attribute names and construction order match the SALAD checkpoint and the saved
Style-SALAD adapters: the state-dict keys depend on the names, and the random initial
values of the trainable HyperLoRA heads depend on the order in which layers are built.

Shapes: B batch, T latent frames, J = 7 latent body parts, D latent width, N text tokens.
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from style_salad.models.hyper_lora import HyperLoRA


@dataclass
class StyleTokens:
    """Style condition of the style cross-attention (instead of a style vector).

    tokens [B, N, D] (already projected to the denoiser width), mask [B, N] (True = valid).
    Optional second token set (inference only): the attention output is
    ``(1 - mix) * attn(tokens) + mix * attn(tokens_b)``.
    """
    tokens: torch.Tensor
    mask: torch.Tensor
    tokens_b: Optional[torch.Tensor] = None
    mask_b: Optional[torch.Tensor] = None
    mix: float = 0.0
    vector: Optional[torch.Tensor] = None  # [B, S] unit style for the HyperLoRAs / gates (hybrid models)

    def repeat(self, n):
        def rep(x):
            return None if x is None else torch.cat([x] * n, dim=0)
        return StyleTokens(rep(self.tokens), rep(self.mask), rep(self.tokens_b), rep(self.mask_b), self.mix,
                           rep(self.vector))


def style_vector(style):
    """The style vector of a condition (vector, StyleTokens with .vector, or None)."""
    if isinstance(style, StyleTokens):
        return style.vector
    return style


def repeat_style(style, n):
    """Repeat a style condition (vector [B, S] or StyleTokens) n times along the batch."""
    if isinstance(style, StyleTokens):
        return style.repeat(n)
    return torch.cat([style] * n, dim=0)


def featurewise_affine(x, scale_shift):
    scale, shift = scale_shift
    return x * (scale + 1) + shift


class DenseFiLM(nn.Module):
    """Map the timestep embedding to a (scale, shift) pair, plus a style-dependent LoRA delta.

    ``style_mask`` [B] (bool) switches the style delta off per row; the 3-branch classifier-free
    guidance uses it to run the unconditional, text and text+style branches in one batch.
    """

    def __init__(self, lora_config, latent_dim):
        super().__init__()
        self.linear = nn.Sequential(
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim * 2),
        )
        self.lora = HyperLoRA(lora_config) if lora_config is not None else None

    def forward(self, cond, style=None, style_mask=None):
        """cond [B, D], style [B, S] or None -> (scale, shift), each [B, 1, 1, D]."""
        x = self.linear[0](cond)
        y = self.linear[1](x)
        style = style_vector(style)
        if style is not None and self.lora is not None:
            A, B = self.lora(style)
            low_rank = torch.einsum("bd,brd->br", x, A)
            delta = self.lora.scale * torch.einsum("bdr,br->bd", B, low_rank)
            if style_mask is not None:
                delta = delta * style_mask[:, None].to(delta.dtype)
            y = y + delta
        return y[:, None, None, :].chunk(2, dim=-1)


class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, key_padding_mask=None):
        """query [B, T1, D], key/value [B, T2, D], key_padding_mask [B, T2] (True = ignore)."""
        B, T1, D = query.size()
        T2 = key.size(1)
        q = self.Wq(query).view(B, T1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.Wk(key).view(B, T2, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.Wv(value).view(B, T2, self.n_heads, self.head_dim).transpose(1, 2)

        weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if key_padding_mask is not None:
            weights = weights.masked_fill(key_padding_mask[:, None, None, :], -1e9)
        weights = self.dropout(F.softmax(weights, dim=-1))
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, T1, D)
        return self.Wo(out)


class StyleCrossAttention(nn.Module):
    """IP-Adapter-like style branch: motion tokens (Q) attend to style tokens (K, V).

    The output projection starts at zero, so an untrained branch leaves SALAD unchanged.
    ``scale`` is the inference-time strength (0 = text only, 1 = training, > 1 = exaggerated).
    """

    def __init__(self, D, n_heads, dropout, scale=1.0, gated=False):
        super().__init__()
        self.attn = MultiheadAttention(D, n_heads, dropout)
        self.norm = nn.LayerNorm(D)
        self.dropout = nn.Dropout(dropout)
        self.scale = float(scale)
        # gated (S2 hybrid): Wo keeps its random init and a zero-init tanh gate per layer closes the
        # branch instead (zeroing both would leave no gradient).
        self.gate = nn.Parameter(torch.zeros(())) if gated else None
        if not gated:
            nn.init.zeros_(self.attn.Wo.weight)
            nn.init.zeros_(self.attn.Wo.bias)

    def forward(self, x_c, style, style_mask=None):
        """x_c [B, L, D] (normalized motion tokens), style StyleTokens -> [B, L, D]."""
        q = self.norm(x_c)
        out = self.attn(q, style.tokens, style.tokens, key_padding_mask=~style.mask)
        if style.tokens_b is not None and style.mix != 0.0:
            out_b = self.attn(q, style.tokens_b, style.tokens_b, key_padding_mask=~style.mask_b)
            out = (1.0 - style.mix) * out + style.mix * out_b
        out = self.scale * self.dropout(out)
        if self.gate is not None:
            out = torch.tanh(self.gate) * out
        if style_mask is not None:
            out = out * style_mask[:, None, None].to(out.dtype)
        return out


class StyleResidualGates(nn.Module):
    """AdaLN-Zero-like style gates (S3): residual branch k is multiplied by (1 + depth * delta_k(s)),
    delta from a small hypernetwork whose last layer starts at zero (start = SALAD).
    Branches: temporal, skeletal, cross, FFN; one gate per channel."""

    BRANCHES = ("temp", "skel", "cross", "ffn")

    def __init__(self, style_dim, D, hidden_dim, depth_scale):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(style_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 4 * D))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.depth_scale = float(depth_scale)

    def forward(self, style, style_mask=None):
        """style [B, S] -> {branch: [B, 1, 1, D] multiplier}."""
        delta = self.depth_scale * self.net(style)
        if style_mask is not None:
            delta = delta * style_mask[:, None].to(delta.dtype)
        return dict(zip(self.BRANCHES, (1.0 + delta)[:, None, None, :].chunk(4, dim=-1)))


def cross_normalize(style_feat, x):
    """S5 (StyleMotif): style features [B, 1|T, J, D] normalized over channels, then given the
    per-token channel mean/std of the content features x [B, T, J, D]."""
    s = (style_feat - style_feat.mean(-1, keepdim=True)) / (style_feat.std(-1, keepdim=True) + 1e-5)
    return s * x.std(-1, keepdim=True) + x.mean(-1, keepdim=True)


class STTransformerLayer(nn.Module):
    """Pre-norm layer: temporal attention -> skeletal attention -> cross attention -> FFN.

    Each residual branch is modulated by its own FiLM (timestep + optional style). With
    ``style_attention`` a second cross attention to style tokens is added next to the text one.
    """

    def __init__(self, lora_config, opt, style_attention=None, gates=None, depth=1.0):
        super().__init__()
        D = opt.latent_dim
        self.skel_attn = MultiheadAttention(D, opt.n_heads, opt.dropout)
        self.skel_norm = nn.LayerNorm(D)
        self.skel_dropout = nn.Dropout(opt.dropout)

        self.temp_attn = MultiheadAttention(D, opt.n_heads, opt.dropout)
        self.temp_norm = nn.LayerNorm(D)
        self.temp_dropout = nn.Dropout(opt.dropout)

        self.cross_attn = MultiheadAttention(D, opt.n_heads, opt.dropout)
        self.cross_src_norm = nn.LayerNorm(D)
        self.cross_tgt_norm = nn.LayerNorm(D)
        self.cross_dropout = nn.Dropout(opt.dropout)

        self.ffn_linear1 = nn.Linear(D, opt.ff_dim)
        self.ffn_linear2 = nn.Linear(opt.ff_dim, D)
        self.ffn_norm = nn.LayerNorm(D)
        self.ffn_dropout = nn.Dropout(opt.dropout)
        self.act = F.relu if opt.activation == "relu" else F.gelu

        self.skel_film = DenseFiLM(lora_config, D)
        self.temp_film = DenseFiLM(lora_config, D)
        self.cross_film = DenseFiLM(lora_config, D)
        self.ffn_film = DenseFiLM(lora_config, D)
        self.style_attn = None
        if style_attention and not style_attention.get("cross_norm"):
            self.style_attn = StyleCrossAttention(D, opt.n_heads, opt.dropout,
                                                  float(style_attention.get("scale", 1.0)),
                                                  gated=bool(style_attention.get("gated", False)))
        self.style_gates = None
        if gates:
            scale = depth if gates.get("depth_scaling", True) else 1.0
            self.style_gates = StyleResidualGates(int(gates["style_dim"]), D, int(gates.get("hidden_dim", 256)), scale)

    def forward(self, x, memory, cond, x_mask, memory_mask, style=None, style_mask=None):
        """x [B, T, J, D], memory [B, N, D], cond [B, D],
        x_mask [B*J, T] and memory_mask [B, N] (True = ignore) -> [B, T, J, D]."""
        B, T, J, D = x.size()
        skel_cond = self.skel_film(cond, style, style_mask)
        temp_cond = self.temp_film(cond, style, style_mask)
        cross_cond = self.cross_film(cond, style, style_mask)
        ffn_cond = self.ffn_film(cond, style, style_mask)
        gate = None
        if self.style_gates is not None and style_vector(style) is not None:
            gate = self.style_gates(style_vector(style), style_mask)

        def gated(branch, value):
            return value if gate is None else value * gate[branch]

        # Temporal attention: each body part attends over time.
        x_t = self.temp_norm(x.transpose(1, 2).reshape(B * J, T, D))
        out = self.temp_dropout(self.temp_attn(x_t, x_t, x_t, key_padding_mask=x_mask))
        x = x + gated("temp", featurewise_affine(out.reshape(B, J, T, D).transpose(1, 2), temp_cond))

        # Skeletal attention: body parts attend to each other within a frame.
        x_s = self.skel_norm(x.reshape(B * T, J, D))
        out = self.skel_dropout(self.skel_attn(x_s, x_s, x_s))
        x = x + gated("skel", featurewise_affine(out.reshape(B, T, J, D), skel_cond))

        # Cross attention: every token attends to the text.
        x_c = self.cross_src_norm(x.reshape(B, T * J, D))
        mem = self.cross_tgt_norm(memory)
        out = self.cross_dropout(self.cross_attn(x_c, mem, mem, key_padding_mask=memory_mask))
        if self.style_attn is not None and isinstance(style, StyleTokens):
            out = out + self.style_attn(x_c, style, style_mask)
        x = x + gated("cross", featurewise_affine(out.reshape(B, T, J, D), cross_cond))

        out = self.ffn_linear2(self.act(self.ffn_linear1(self.ffn_norm(x))))
        return x + gated("ffn", featurewise_affine(self.ffn_dropout(out), ffn_cond))


class SkipTransformer(nn.Module):
    """U-Net-like stack: input blocks, a middle block, and output blocks fed by skip connections."""

    def __init__(self, lora_config, opt, style_attention=None, gates=None):
        super().__init__()
        if opt.n_layers % 2 != 1:
            raise ValueError(f"n_layers must be odd for SkipTransformer, got {opt.n_layers}")
        half = (opt.n_layers - 1) // 2
        n = opt.n_layers
        # Construction order kept (middle, then input/output pairs) so older runs keep their init.
        self.input_blocks = nn.ModuleList()
        self.middle_block = STTransformerLayer(lora_config, opt, style_attention, gates, (half + 1) / n)
        self.output_blocks = nn.ModuleList()
        self.skip_blocks = nn.ModuleList()
        for i in range(half):
            self.input_blocks.append(STTransformerLayer(lora_config, opt, style_attention, gates, (i + 1) / n))
            self.output_blocks.append(STTransformerLayer(lora_config, opt, style_attention, gates, (half + 2 + i) / n))
            self.skip_blocks.append(nn.Linear(opt.latent_dim * 2, opt.latent_dim))
        # S5: StyleMotif cross-normalization before the middle block, scaled by gamma.
        self.cross_norm_gamma = None
        if style_attention and style_attention.get("cross_norm"):
            self.cross_norm_gamma = float(style_attention.get("gamma", 0.6))

    def forward(self, x, timestep_emb, word_emb, sa_mask, ca_mask, style=None, style_mask=None):
        """x [B, T, J, D], timestep_emb [B, D], word_emb [B, N, D],
        sa_mask [B*J, T], ca_mask [B, N] (True = ignore) -> [B, T, J, D]."""
        def layer(block, x):
            return block(x, word_emb, timestep_emb, sa_mask, ca_mask, style=style, style_mask=style_mask)

        skips = []
        for block in self.input_blocks:
            x = layer(block, x)
            skips.append(x)
        if self.cross_norm_gamma is not None and isinstance(style, StyleTokens):
            x = x + self.cross_norm_gamma * self._cross_norm_term(style, x, style_mask)
        x = layer(self.middle_block, x)
        for block, skip in zip(self.output_blocks, self.skip_blocks):
            x = layer(block, skip(torch.cat([x, skips.pop()], dim=-1)))
        return x

    def _cross_norm_term(self, style, x, style_mask):
        """style.tokens [B, J, D] (per body part, see HyperLoRADenoiser.style_tokens) -> [B, T, J, D]."""
        B, T, J, D = x.shape
        feat = style.tokens.view(B, 1, J, D)
        term = cross_normalize(feat, x)
        if style.tokens_b is not None and style.mix != 0.0:
            term = (1.0 - style.mix) * term + style.mix * cross_normalize(style.tokens_b.view(B, 1, J, D), x)
        if style_mask is not None:
            term = term * style_mask[:, None, None, None].to(term.dtype)
        return term
