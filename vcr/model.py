"""Visuomotor Coordination Representation (VCR) forecasting model.

State layout (28-D per step, canonicalized to the last observed head pose):
    [0:4]   head rotation quaternion (w, x, y, z)
    [4:7]   head position
    [7:10]  gaze endpoint
    [10:28] upper-body joints: L/R shoulder, L/R elbow, L/R wrist (6 x 3)
"""
import torch
import torch.nn as nn
from torchvision.models.video import r3d_18

from .unet1d import ConditionalUnet1D


class VisualEncoder(nn.Module):
    """3D ResNet-18 mapping an egocentric clip [B, 3, T, H, W] to one 128-D embedding."""

    def __init__(self, out_dim=128, pretrained=True):
        super().__init__()
        self.model = r3d_18(weights="KINETICS400_V1" if pretrained else None)
        self.model.stem = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.model.fc = nn.Linear(512, out_dim)

    def forward(self, frames):
        return self.model(frames)


class CrossAttention(nn.Module):
    """Stacked cross-attention layers with residual connections and layer norm."""

    def __init__(self, dim, num_heads=8, num_layers=4, dropout=0.1):
        super().__init__()
        self.attention_layers = nn.ModuleList(
            [nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True) for _ in range(num_layers)]
        )
        self.layer_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])

    def forward(self, query, context):
        for attn, norm in zip(self.attention_layers, self.layer_norms):
            query = norm(query + attn(query, context, context)[0])
        return query


class CoordinationEncoder(nn.Module):
    """Structured fusion of the head-gaze (HG) and head-gaze-upper-body (HGU) pathways."""

    def __init__(self, dim=128, obs_steps=10, num_heads=8, num_layers=3):
        super().__init__()
        self.quat_proj = nn.Linear(4, 64)
        self.head_gaze_proj = nn.Linear(3, 32)  # head position and gaze endpoint
        self.joint_proj = nn.Linear(3, 32)
        self.hga_proj = nn.Linear(64 + 2 * 32 + 6 * 32, dim)  # f_proj

        self.vids_hg_attn = CrossAttention(dim)
        self.vids_hga_attn = CrossAttention(dim)

        self.pos_embed = nn.Parameter(torch.zeros(1, obs_steps, dim))
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, batch_first=True)
        self.temporal_transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, obs, visual):
        B, T, _ = obs.shape
        rot = self.quat_proj(obs[..., :4])
        head_gaze = self.head_gaze_proj(obs[..., 4:10].reshape(B, T, 2, 3)).flatten(2)
        joints = self.joint_proj(obs[..., 10:].reshape(B, T, 6, 3)).flatten(2)

        k_hg = torch.cat([rot, head_gaze], dim=-1)
        k_hgu = self.hga_proj(torch.cat([rot, head_gaze, joints], dim=-1))

        v = visual.unsqueeze(1).expand(-1, T, -1)
        fused = self.vids_hg_attn(k_hg, v) + self.vids_hga_attn(k_hgu, v)
        return self.temporal_transformer(fused + self.pos_embed[:, :T])


class VCR(nn.Module):
    """Encodes past states and egocentric frames, and predicts the diffusion noise."""

    def __init__(self, obs_steps=10, pred_steps=10, state_dim=28, pretrained_visual=True):
        super().__init__()
        self.pred_steps, self.state_dim = pred_steps, state_dim
        self.visual_encoder = VisualEncoder(128, pretrained_visual)
        self.coord_encoder = CoordinationEncoder(128, obs_steps)
        # The conditioning vector c is a projection of the encoded sequence and the visual embedding.
        self.cond_proj = nn.Linear(128 * obs_steps + 128, 256)
        self.denoiser = ConditionalUnet1D(state_dim, global_cond_dim=256)

    def encode(self, obs, frames):
        visual = self.visual_encoder(frames)
        seq = self.coord_encoder(obs, visual)
        return self.cond_proj(torch.cat([seq.flatten(1), visual], dim=1))

    def forward(self, noisy_future, timesteps, obs, frames):
        return self.denoiser(noisy_future, timesteps, self.encode(obs, frames))

    @torch.no_grad()
    def sample(self, obs, frames, scheduler, generator=None):
        cond = self.encode(obs, frames)
        x = torch.randn((len(obs), self.pred_steps, self.state_dim), device=obs.device, generator=generator)
        for t in scheduler.timesteps:
            eps = self.denoiser(x, t.to(obs.device).expand(len(obs)), cond)
            x = scheduler.step(eps, t, x, generator=generator).prev_sample
        return x
