"""Temporal U-Net denoiser.

Adapted from Diffusion Policy (https://github.com/real-stanford/diffusion_policy),
Copyright (c) 2023 Columbia Artificial Intelligence and Robotics Lab, MIT License.
See THIRD_PARTY_NOTICES.md.
"""
import math

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000) / (half - 1)))
        emb = x[:, None] * freq[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish"""

    def __init__(self, in_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, n_groups=8):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups),
        ])
        self.cond_encoder = nn.Sequential(
            nn.Mish(), nn.Linear(cond_dim, out_channels), Rearrange("batch t -> batch t 1")
        )
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x, cond):
        out = self.blocks[0](x) + self.cond_encoder(cond)
        return self.blocks[1](out) + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, state_dim, global_cond_dim, step_embed_dim=128, down_dims=(512, 1024, 2048), kernel_size=3):
        super().__init__()
        dims = [state_dim] + list(down_dims)
        in_out = list(zip(dims[:-1], dims[1:]))
        cond_dim = step_embed_dim + global_cond_dim

        def block(i, o):
            return ConditionalResidualBlock1D(i, o, cond_dim, kernel_size)

        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(step_embed_dim),
            nn.Linear(step_embed_dim, step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(step_embed_dim * 4, step_embed_dim),
        )
        self.down_modules = nn.ModuleList([
            nn.ModuleList([
                block(i, o), block(o, o),
                nn.Conv1d(o, o, 2, 2, 1) if n < len(in_out) - 1 else nn.Identity(),
            ])
            for n, (i, o) in enumerate(in_out)
        ])
        self.mid_modules = nn.ModuleList([block(dims[-1], dims[-1]), block(dims[-1], dims[-1])])
        self.up_modules = nn.ModuleList([
            nn.ModuleList([block(o * 2, i), block(i, i), nn.ConvTranspose1d(i, i, 2, 2, 1)])
            for i, o in reversed(in_out[1:])
        ])
        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size), nn.Conv1d(down_dims[0], state_dim, 1)
        )

    def forward(self, sample, timesteps, global_cond):
        """sample: [B, T, state_dim], timesteps: [B], global_cond: [B, C] -> [B, T, state_dim]"""
        cond = torch.cat([self.diffusion_step_encoder(timesteps), global_cond], dim=-1)
        x, skips = sample.transpose(1, 2), []
        for res1, res2, down in self.down_modules:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = down(x)
        for mid in self.mid_modules:
            x = mid(x, cond)
        for res1, res2, up in self.up_modules:
            x = up(res2(res1(torch.cat((x, skips.pop()), dim=1), cond), cond))
        return self.final_conv(x).transpose(1, 2)
