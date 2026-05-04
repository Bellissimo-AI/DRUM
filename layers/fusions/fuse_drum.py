import torch
import torch.nn as nn
import torch.nn.functional as F


class DRUMFuseLayer(nn.Module):
    """DRUM (Dense Reliability Utilization Module) fusion layer.

    Coarse-grid soft-region assignment: gates are computed on a downsampled
    BEV grid (gate_stride) and upsampled back to full resolution, reducing
    compute while preserving spatial structure.

    Args:
        cam_channels:    Camera BEV feature channels.
        lidar_channels:  LiDAR BEV feature channels.
        out_channels:    Fused output channels (defaults to cam_channels).
        gate_regions:    Number of soft regions R.
        reduction:       MLP bottleneck factor.
        region_dim:      Region query / assignment dimension.
        gate_stride:     Avg-pool stride for the gating grid.
        competitive_gating: If True, use softmax competitive modality weights
                           instead of independent sigmoid gates.
    """

    def __init__(
        self,
        cam_channels,
        lidar_channels,
        out_channels=None,
        gate_regions=9,
        reduction=16,
        region_dim=16,
        gate_stride=2,
        competitive_gating=False,
    ):
        super().__init__()
        self.cam_channels    = cam_channels
        self.lidar_channels  = lidar_channels
        self.out_channels    = out_channels if out_channels else cam_channels
        self.gate_regions    = gate_regions
        self.region_dim      = region_dim
        self.gate_stride     = gate_stride
        self.competitive_gating = competitive_gating

        self.region_queries = nn.Parameter(torch.randn(1, gate_regions, region_dim))
        self.region_proj    = nn.Conv2d(cam_channels + lidar_channels, region_dim, kernel_size=1)

        gate_input_dim = cam_channels + lidar_channels + region_dim
        hidden = gate_input_dim // reduction
        self.shared_cam_gate = nn.Sequential(
            nn.Linear(gate_input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, cam_channels),
            nn.Sigmoid(),
        )
        self.shared_lidar_gate = nn.Sequential(
            nn.Linear(gate_input_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, lidar_channels),
            nn.Sigmoid(),
        )
        if self.competitive_gating:
            self.shared_comp_gate = nn.Sequential(
                nn.Linear(gate_input_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 2),
            )

        self.cam_transform   = nn.Conv2d(cam_channels,   self.out_channels, kernel_size=3, padding=1)
        self.lidar_transform = nn.Conv2d(lidar_channels, self.out_channels, kernel_size=3, padding=1)
        self.fusion_conv     = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=1)

        self.register_buffer('temperature', torch.tensor(0.2))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _downsample(self, x):
        s = self.gate_stride
        return F.avg_pool2d(x, kernel_size=s, stride=s) if s > 1 else x

    def _soft_region_assignment(self, spatial_feat):
        B, C, H, W = spatial_feat.shape
        proj = self.region_proj(spatial_feat).view(B, self.region_dim, H * W).permute(0, 2, 1)
        queries = self.region_queries.expand(B, -1, -1)
        sim = torch.bmm(
            F.normalize(proj, dim=-1),
            F.normalize(queries, dim=-1).transpose(1, 2),
        )
        temp = torch.clamp(self.temperature, min=0.1, max=10.0)
        weights = torch.softmax(sim / (temp + 1e-8), dim=-1)
        return weights.permute(0, 2, 1).view(B, self.gate_regions, H, W)

    def _region_pool(self, feat, assignment):
        B, C, H, W = feat.shape
        assignment = assignment / (assignment.sum(dim=(-2, -1), keepdim=True) + 1e-8)
        return torch.bmm(
            assignment.view(B, self.gate_regions, H * W),
            feat.view(B, C, H * W).transpose(1, 2),
        )

    def _regularization_loss(self, assignment):
        B, R, H, W = assignment.shape
        flat = assignment.view(B, R, H * W)
        eps = 1e-8
        entropy_loss = torch.abs(
            (-flat * torch.log(flat + eps)).sum(dim=1).mean()
            - torch.log(torch.tensor(R, dtype=torch.float32, device=assignment.device)) * 0.6
        )
        usage = flat.sum(dim=-1) / (H * W + eps)
        usage_cv = torch.std(usage, dim=1) / (usage.mean(dim=1, keepdim=True).squeeze(1) + eps)
        load_balance_loss = usage_cv.mean()
        return entropy_loss, load_balance_loss

    def _gate_forward(self, cam_bev, lidar_bev):
        B, C_cam, H, W = cam_bev.shape
        _, C_lidar, _, _ = lidar_bev.shape

        cat_lr   = self._downsample(torch.cat([cam_bev, lidar_bev], dim=1))
        cam_lr   = self._downsample(cam_bev)
        lidar_lr = self._downsample(lidar_bev)

        assignment = self._soft_region_assignment(cat_lr)
        cam_region   = self._region_pool(cam_lr,   assignment)
        lidar_region = self._region_pool(lidar_lr, assignment)

        queries     = self.region_queries.expand(B, -1, -1)
        gate_input  = torch.cat([cam_region, lidar_region, queries], dim=-1)
        gate_flat   = gate_input.view(B * self.gate_regions, -1)

        cam_gates   = self.shared_cam_gate(gate_flat).view(B, self.gate_regions, C_cam)
        lidar_gates = self.shared_lidar_gate(gate_flat).view(B, self.gate_regions, C_lidar)

        cam_gates_lr   = torch.einsum('brc,brhw->bchw', cam_gates,   assignment)
        lidar_gates_lr = torch.einsum('brc,brhw->bchw', lidar_gates, assignment)
        comp_logits_lr = None
        if self.competitive_gating:
            comp_logits = self.shared_comp_gate(gate_flat).view(B, self.gate_regions, 2)
            comp_logits_lr = torch.einsum('brm,brhw->bmhw', comp_logits, assignment)

        if self.gate_stride > 1:
            up = lambda t: F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)
            cam_gates_spatial   = up(cam_gates_lr)
            lidar_gates_spatial = up(lidar_gates_lr)
            comp_logits_spatial = up(comp_logits_lr) if comp_logits_lr is not None else None
        else:
            cam_gates_spatial   = cam_gates_lr
            lidar_gates_spatial = lidar_gates_lr
            comp_logits_spatial = comp_logits_lr

        return cam_gates_spatial, lidar_gates_spatial, assignment, cam_gates, lidar_gates, comp_logits_spatial

    def _fuse(self, cam_bev, lidar_bev, cam_gates_spatial, lidar_gates_spatial, comp_logits_spatial):
        if self.competitive_gating:
            w = F.softmax(comp_logits_spatial, dim=1)
            fused = (
                self.cam_transform(cam_bev)   * w[:, 0:1]
                + self.lidar_transform(lidar_bev) * w[:, 1:2]
            )
        else:
            fused = (
                self.cam_transform(cam_bev   * cam_gates_spatial)
                + self.lidar_transform(lidar_bev * lidar_gates_spatial)
            )
        return self.fusion_conv(fused)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def forward(self, cam_bev, lidar_bev):
        cam_g, lidar_g, assignment, _, _, comp_logits = self._gate_forward(cam_bev, lidar_bev)
        entropy_loss, lb_loss = self._regularization_loss(assignment)
        aux_losses = {'entropy_loss': entropy_loss, 'load_balance_loss': lb_loss}
        fused = self._fuse(cam_bev, lidar_bev, cam_g, lidar_g, comp_logits)
        return fused, aux_losses

    def forward_with_vis(self, cam_bev, lidar_bev):
        B, C_cam, H, W = cam_bev.shape
        cam_g, lidar_g, assignment, cam_gates, lidar_gates, comp_logits = (
            self._gate_forward(cam_bev, lidar_bev)
        )
        entropy_loss, lb_loss = self._regularization_loss(assignment)
        aux_losses = {'entropy_loss': entropy_loss, 'load_balance_loss': lb_loss}
        fused = self._fuse(cam_bev, lidar_bev, cam_g, lidar_g, comp_logits)

        vis_assignment = assignment
        if self.gate_stride > 1:
            vis_assignment = F.interpolate(
                assignment, size=(H, W), mode='bilinear', align_corners=False
            )

        vis_info = {
            'assignment_weights':        vis_assignment,
            'assignment_weights_coarse': assignment,
            'cam_gates_spatial':         cam_g,
            'lidar_gates_spatial':       lidar_g,
            'cam_gates':                 cam_gates,
            'lidar_gates':               lidar_gates,
        }
        if comp_logits is not None:
            vis_info['comp_weights_spatial'] = F.softmax(comp_logits, dim=1)
        return fused, aux_losses, vis_info
