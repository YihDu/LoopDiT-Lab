# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# Forked from sihyun-yu/REPA@67f714503e3892f993844aab088ffc5791c92613
# P0 fixes:
#   - True teacher-free path (no projectors, no extra init RNG, no UnboundLocalError)
#   - SiT-S decoder_hidden_size matches hidden_size (384)
#   - Explicit class_dropout_prob and external force_drop_ids support
#   - Safe qk_norm default and optional sublayer residual scaling hooks
#   - Pure-PyTorch fallback for timm PatchEmbed/Attention/Mlp when timm is absent

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbed(nn.Module):
    """Drop-in compatible with timm.models.vision_transformer.PatchEmbed."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 2,
        in_chans: int = 4,
        embed_dim: int = 768,
        bias: bool = True,
    ):
        super().__init__()
        img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (optional affine weight)."""

    def __init__(self, dim: int, elementwise_affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(dtype=x.dtype)
        return out * self.weight if self.weight is not None else out


def build_2d_rope_cache(
    grid_size: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute 2D axial rotary (cos, sin) tables of shape [1, 1, H*W, head_dim]."""
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
    quarter = head_dim // 4
    freqs = theta ** (-torch.arange(0, quarter, dtype=torch.float32, device=device) / quarter)
    coords = torch.arange(grid_size, dtype=torch.float32, device=device)
    grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
    angles_y = grid_y.reshape(-1, 1) * freqs.unsqueeze(0)  # [N, D/4]
    angles_x = grid_x.reshape(-1, 1) * freqs.unsqueeze(0)  # [N, D/4]
    # Duplicate each half for rotate-half pairing: [y, y, x, x] -> [N, D]
    angles = torch.cat([angles_y, angles_y, angles_x, angles_x], dim=-1)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    return cos, sin


def _rotate_half_axial(x: torch.Tensor) -> torch.Tensor:
    """Rotate-half within each 2D axis half ([..., D/2] for y and [..., D/2] for x)."""
    y_part, x_part = x.chunk(2, dim=-1)
    y1, y2 = y_part.chunk(2, dim=-1)
    x1, x2 = x_part.chunk(2, dim=-1)
    return torch.cat([-y2, y1, -x2, x1], dim=-1)


def apply_2d_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_d = cos.to(device=q.device, dtype=torch.float32)
    sin_d = sin.to(device=q.device, dtype=torch.float32)
    qf, kf = q.float(), k.float()
    q_out = (qf * cos_d + _rotate_half_axial(qf) * sin_d).to(dtype=q.dtype)
    k_out = (kf * cos_d + _rotate_half_axial(kf) * sin_d).to(dtype=k.dtype)
    return q_out, k_out


class Attention(nn.Module):
    """Multi-head self-attention compatible with timm state_dict keys + optional QK-Norm & 2D-RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = hasattr(F, "scaled_dot_product_attention")

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope_cos_sin is not None:
            q, k = apply_2d_rope(q, k, rope_cos_sin[0], rope_cos_sin[1])

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """Standard 2-layer MLP compatible with timm state_dict keys."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class SwiGLUMlp(nn.Module):
    """Parameter-matched SwiGLU FFN (LightningDiT / LLaMA convention: 2/3 * 4d rounded to multiple of 8)."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        base_hidden = hidden_features or (4 * in_features)
        swiglu_hidden = int((2 * base_hidden) // 3)
        swiglu_hidden = ((swiglu_hidden + 7) // 8) * 8
        self.w12 = nn.Linear(in_features, 2 * swiglu_hidden, bias=bias)
        self.w3 = nn.Linear(swiglu_hidden, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * up)


def build_mlp(hidden_size: int, projector_dim: int, z_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_size, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, z_dim),
    )


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def positional_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.positional_embedding(t, dim=self.frequency_embedding_size).to(t.dtype)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations and handles CFG label dropout."""

    def __init__(self, num_classes: int, hidden_size: int, dropout_prob: float):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(
        self,
        labels: torch.Tensor,
        force_drop_ids: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if force_drop_ids is None:
            drop_ids = (
                torch.rand(labels.shape[0], device=labels.device, generator=generator)
                < self.dropout_prob
            )
        else:
            drop_ids = force_drop_ids.bool()
        return torch.where(drop_ids, torch.full_like(labels, self.num_classes), labels)

    def forward(
        self,
        labels: torch.Tensor,
        train: bool,
        force_drop_ids: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids=force_drop_ids, generator=generator)
        return self.embedding_table(labels)


def _make_norm(norm_type: str, dim: int, *, elementwise_affine: bool = False, eps: float = 1e-6) -> nn.Module:
    if norm_type == "layernorm":
        return nn.LayerNorm(dim, elementwise_affine=elementwise_affine, eps=eps)
    if norm_type == "rmsnorm":
        return RMSNorm(dim, elementwise_affine=elementwise_affine, eps=eps)
    raise ValueError(f"Unsupported norm_type: {norm_type!r}")


class SiTBlock(nn.Module):
    """A SiT block supporting both classic (LayerNorm+GELU) and modern (RMSNorm+SwiGLU+2D-RoPE) primitives."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, **block_kwargs):
        super().__init__()
        qk_norm = bool(block_kwargs.get("qk_norm", False))
        norm_type = str(block_kwargs.get("norm_type", "layernorm"))
        ffn_type = str(block_kwargs.get("ffn_type", "gelu"))
        qk_norm_cls = RMSNorm if norm_type == "rmsnorm" else nn.LayerNorm

        self.norm1 = _make_norm(norm_type, hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=qk_norm,
            norm_layer=qk_norm_cls,
        )
        if "fused_attn" in block_kwargs:
            self.attn.fused_attn = bool(block_kwargs["fused_attn"])
        self.norm2 = _make_norm(norm_type, hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        if ffn_type == "gelu":
            approx_gelu = lambda: nn.GELU(approximate="tanh")
            self.mlp: nn.Module = Mlp(
                in_features=hidden_size,
                hidden_features=mlp_hidden_dim,
                act_layer=approx_gelu,
                drop=0.0,
            )
        elif ffn_type == "swiglu":
            self.mlp = SwiGLUMlp(in_features=hidden_size, hidden_features=mlp_hidden_dim)
        else:
            raise ValueError(f"Unsupported ffn_type: {ffn_type!r}")

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        residual_scale_attn: float | torch.Tensor = 1.0,
        residual_scale_mlp: float | torch.Tensor = 1.0,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        norm1_override: Optional[nn.Module] = None,
        norm2_override: Optional[nn.Module] = None,
        adaln_override: Optional[nn.Module] = None,
        return_deltas: bool = False,
    ):
        adaln_mod = adaln_override if adaln_override is not None else self.adaLN_modulation
        n1 = norm1_override if norm1_override is not None else self.norm1
        n2 = norm2_override if norm2_override is not None else self.norm2

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            adaln_mod(c).chunk(6, dim=-1)
        )
        attn_delta = gate_msa.unsqueeze(1) * self.attn(
            modulate(n1(x), shift_msa, scale_msa),
            rope_cos_sin=rope_cos_sin,
        )
        if not (isinstance(residual_scale_attn, (int, float)) and residual_scale_attn == 1.0):
            attn_delta = residual_scale_attn * attn_delta
        x = x + attn_delta

        mlp_delta = gate_mlp.unsqueeze(1) * self.mlp(modulate(n2(x), shift_mlp, scale_mlp))
        if not (isinstance(residual_scale_mlp, (int, float)) and residual_scale_mlp == 1.0):
            mlp_delta = residual_scale_mlp * mlp_delta
        x = x + mlp_delta

        if return_deltas:
            return x, (attn_delta, mlp_delta)
        return x


class FinalLayer(nn.Module):
    """The final layer of SiT."""

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class SiT(nn.Module):
    """Dense Diffusion Transformer backbone (repa_sit_linear_v1 reference)."""

    def __init__(
        self,
        path_type: str = "linear",
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 1152,
        decoder_hidden_size: Optional[int] = None,
        encoder_depth: Optional[int] = None,
        depth: int = 28,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.1,
        num_classes: int = 1000,
        use_cfg: bool = False,
        z_dims: Optional[list[int]] = None,
        projector_dim: int = 2048,
        alignment_enabled: bool = False,
        **block_kwargs,
    ):
        super().__init__()
        if decoder_hidden_size is None:
            decoder_hidden_size = hidden_size
        if decoder_hidden_size != hidden_size:
            raise ValueError(
                f"decoder_hidden_size ({decoder_hidden_size}) must match hidden_size ({hidden_size})."
            )

        self.path_type = path_type
        self.input_size = input_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.decoder_hidden_size = decoder_hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.class_dropout_prob = class_dropout_prob
        self.use_cfg = use_cfg or (class_dropout_prob > 0)
        self.num_classes = num_classes
        self.alignment_enabled = bool(alignment_enabled and z_dims)
        self.z_dims = list(z_dims) if self.alignment_enabled and z_dims else []
        self.encoder_depth = encoder_depth if self.alignment_enabled else None

        if self.alignment_enabled:
            if self.encoder_depth is None or not (1 <= self.encoder_depth <= depth):
                raise ValueError(
                    f"alignment_enabled requires 1 <= encoder_depth <= depth ({depth}), got {self.encoder_depth}"
                )

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList(
            [SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(decoder_hidden_size, patch_size, self.out_channels)

        # Initialize backbone BEFORE optional projectors so alignment_enabled never perturbs backbone init RNG.
        self.initialize_weights()

        if self.alignment_enabled:
            self.projectors = nn.ModuleList(
                [build_mlp(hidden_size, projector_dim, z_dim) for z_dim in self.z_dims]
            )
            self._init_projectors()
        else:
            self.projectors = None

    def _init_projectors(self) -> None:
        if self.projectors is None:
            return
        for m in self.projectors.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches**0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x: torch.Tensor, patch_size: Optional[int] = None) -> torch.Tensor:
        c = self.out_channels
        p = self.x_embedder.patch_size[0] if patch_size is None else patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(shape=(x.shape[0], c, h * p, w * p))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        force_drop_ids: Optional[torch.Tensor] = None,
        return_logvar: bool = False,
    ):
        del return_logvar
        x = self.x_embedder(x) + self.pos_embed
        N, T, D = x.shape

        t_embed = self.t_embedder(t)
        y_embed = self.y_embedder(y, self.training, force_drop_ids=force_drop_ids)
        c = t_embed + y_embed

        zs = None
        for i, block in enumerate(self.blocks):
            x = block(x, c)
            if self.alignment_enabled and (i + 1) == self.encoder_depth:
                assert self.projectors is not None
                zs = [projector(x.reshape(-1, D)).reshape(N, T, -1) for projector in self.projectors]

        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        return x, zs


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False, extra_tokens: int = 0):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid: np.ndarray):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def SiT_XL_2(**kwargs):
    return SiT(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


def SiT_XL_4(**kwargs):
    return SiT(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=4, num_heads=16, **kwargs)


def SiT_XL_8(**kwargs):
    return SiT(depth=28, hidden_size=1152, decoder_hidden_size=1152, patch_size=8, num_heads=16, **kwargs)


def SiT_L_2(**kwargs):
    return SiT(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=2, num_heads=16, **kwargs)


def SiT_L_4(**kwargs):
    return SiT(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=4, num_heads=16, **kwargs)


def SiT_L_8(**kwargs):
    return SiT(depth=24, hidden_size=1024, decoder_hidden_size=1024, patch_size=8, num_heads=16, **kwargs)


def SiT_B_2(**kwargs):
    return SiT(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=2, num_heads=12, **kwargs)


def SiT_B_4(**kwargs):
    return SiT(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=4, num_heads=12, **kwargs)


def SiT_B_8(**kwargs):
    return SiT(depth=12, hidden_size=768, decoder_hidden_size=768, patch_size=8, num_heads=12, **kwargs)


def SiT_S_2(**kwargs):
    return SiT(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=2, num_heads=6, **kwargs)


def SiT_S_4(**kwargs):
    return SiT(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=4, num_heads=6, **kwargs)


def SiT_S_8(**kwargs):
    return SiT(depth=12, hidden_size=384, decoder_hidden_size=384, patch_size=8, num_heads=6, **kwargs)


SiT_models = {
    "SiT-XL/2": SiT_XL_2,
    "SiT-XL/4": SiT_XL_4,
    "SiT-XL/8": SiT_XL_8,
    "SiT-L/2": SiT_L_2,
    "SiT-L/4": SiT_L_4,
    "SiT-L/8": SiT_L_8,
    "SiT-B/2": SiT_B_2,
    "SiT-B/4": SiT_B_4,
    "SiT-B/8": SiT_B_8,
    "SiT-S/2": SiT_S_2,
    "SiT-S/4": SiT_S_4,
    "SiT-S/8": SiT_S_8,
}
