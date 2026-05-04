import kornia
import mmcv
import mmdet3d
import torch
import torch.nn as nn

from layers.backbones.lss_fpn import LSSFPN
from layers.heads.bev_depth_head import BEVDepthHead
from layers.fusions.fuse_drum import DRUMFuseLayer

__all__ = ['BEVDepth', 'BEVDepthLiDAR']


class BEVDepth(nn.Module):
    def __init__(self, backbone_conf, head_conf, is_train_depth=False, use_cam=True):
        super().__init__()
        if use_cam:
            self.backbone = LSSFPN(**backbone_conf)
        self.head = BEVDepthHead(**head_conf)
        self.is_train_depth = is_train_depth

    def forward(self, x, mats_dict, timestamps=None):
        imgs, _ = x
        imgs_bev, depth_pred = self.backbone(imgs, mats_dict, timestamps, is_return_depth=True)
        imgs_bev = self.bev_augment_image(imgs_bev, mats_dict['bda_mat'])
        preds = self.head(imgs_bev)
        return preds, depth_pred

    def bev_augment_image(self, x, bda_mat):
        b, _, h, w = x.shape
        h, w = h - 1, w - 1
        center = kornia.geometry.get_affine_matrix2d(
            torch.Tensor([w/2, h/2]).unsqueeze(0),
            torch.Tensor([0, 0]).unsqueeze(0),
            torch.Tensor([1, 1]).unsqueeze(0),
            torch.Tensor([0]),
        ).repeat(b, 1, 1).cuda()
        uncenter = kornia.geometry.get_affine_matrix2d(
            torch.Tensor([-w/2, -h/2]).unsqueeze(0),
            torch.Tensor([0, 0]).unsqueeze(0),
            torch.Tensor([1, 1]).unsqueeze(0),
            torch.Tensor([0]),
        ).repeat(b, 1, 1).cuda()
        mat = center @ bda_mat[:, :3, :3] @ uncenter
        return kornia.geometry.warp_affine(x, mat[:, :2, :3], dsize=x.size()[2:])

    def get_targets(self, gt_boxes, gt_labels):
        return self.head.get_targets(gt_boxes, gt_labels)

    def loss(self, targets, preds_dicts):
        return self.head.loss(targets, preds_dicts)

    def get_bboxes(self, preds_dicts, img_metas=None, img=None, rescale=False):
        return self.head.get_bboxes(preds_dicts, img_metas, img, rescale)


class BEVDepthLiDAR(BEVDepth):
    """BEVDepth with LiDAR and DRUM (Dense Reliability Utilization Module) fusion."""

    def __init__(
        self,
        backbone_conf,
        head_conf,
        lidar_conf,
        is_train_depth=False,
        use_cam=True,
        use_lidar=True,
        gate_regions=9,
        competitive_gating=False,
        cam_channels=80,
        lidar_channels=256,
        fuse_layer_in_channels=336,
        # kept for checkpoint compat
        use_gating=True,
        **kwargs,
    ):
        super().__init__(backbone_conf, head_conf, is_train_depth=False, use_cam=use_cam)
        self.use_cam   = use_cam
        self.use_lidar = use_lidar
        self.gate_regions       = gate_regions
        self.competitive_gating = competitive_gating

        if use_lidar:
            self.lidar_encoder = mmdet3d.models.build_model(
                mmcv.Config({"model": lidar_conf}).model
            )

        if use_cam and use_lidar:
            self.bev_fuse = DRUMFuseLayer(
                cam_channels=cam_channels,
                lidar_channels=lidar_channels,
                out_channels=fuse_layer_in_channels,
                gate_regions=gate_regions,
                competitive_gating=competitive_gating,
            )

    def forward(self, x, mats_dict, lidar_oracle=None, timestamps=None):
        img, lidar = x
        depth_pred = img_bev = lidar_bev = lidar_bev_ret = cam_bev_ret = None

        if self.use_cam:
            img_bev, depth_pred = self.backbone(
                img, mats_dict, lidar_oracle, timestamps, is_return_depth=True
            )
            img_bev     = self.bev_augment_image(img_bev, mats_dict['bda_mat'])
            cam_bev_ret = img_bev

        if self.use_lidar:
            batch_size = len(lidar)
            voxels, num_points, coors = self.lidar_encoder.voxelize(lidar)
            voxel_feats = self.lidar_encoder.pts_voxel_encoder(voxels, num_points, coors)
            lidar_bev   = self.lidar_encoder.pts_middle_encoder(voxel_feats, coors, batch_size)
            lidar_bev_ret = lidar_bev

        aux_losses = {}
        if self.use_lidar and self.use_cam:
            if lidar_bev.shape[-2:] != img_bev.shape[-2:]:
                lidar_bev = torch.nn.functional.upsample(
                    lidar_bev, size=(img_bev.shape[2], img_bev.shape[3])
                )
            bev_fused, aux_losses = self.bev_fuse(img_bev, lidar_bev)
        elif self.use_cam:
            bev_fused = img_bev
        elif self.use_lidar:
            bev_fused = lidar_bev

        preds = self.head(bev_fused)
        return preds, depth_pred, lidar_bev_ret, cam_bev_ret, aux_losses
