import json
import math
import os
import re
import sys
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Tuple

import kornia
import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.nn.parallel
import torch.utils.data
import torch.utils.data as tdata
import torch.utils.data.distributed
import torchvision
from mmdet3d.core import LiDARInstance3DBoxes
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.core import LightningModule
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
from scipy.spatial.transform import Rotation
from torch.cuda.amp.autocast_mode import autocast
from torch.optim.lr_scheduler import LambdaLR, MultiStepLR

from dataset.src.aimotive_dataset import AiMotiveDataset, collate_aim
from models.bev_depth import BEVDepthLiDAR
from utils.eval import MAPCalculator
from exps.configs.drum import *


class BEVDepthLightningModel(LightningModule):
    def __init__(
        self,
        data_root=data_root,
        out_path=out_path,
        batch_size_per_device=batch_size,
        class_names=CLASSES,
        backbone_conf=backbone_conf,
        head_conf=head_conf,
        bda_aug_conf=bda_aug_conf,
        lidar_conf=lidar_conf,
        use_cam=use_cam,
        use_lidar=use_lidar,
        use_radar=use_radar,
        use_gating=use_gating,
        gate_regions=gate_regions,
        competitive_gating=False,
        look_back=look_back,
        look_forward=look_forward,
        fuse_layer_in_channels=fuse_layer_in_channels,
        use_depth_loss=use_depth_loss,
        gating_lambda=gating_lambda,
        depth_lambda=depth_lambda,
        light_lr_schedule=False,
        light_nr_weighting=False,
        light_nr_weight_night=1.3,
        light_nr_weight_rain=1.3,
        no_R1=False,
        no_R2=False,
        **kwargs,
    ):
        legacy_nr = kwargs.pop('light_nr_weight', None)
        if legacy_nr is not None:
            light_nr_weight_night = light_nr_weight_rain = float(legacy_nr)
        super().__init__()
        self.save_dir = Path(out_path) / 'outputs'
        self.use_radar  = use_radar
        self.use_lidar  = use_lidar
        self.use_cam    = use_cam
        self.use_gating = use_gating
        self.gate_regions       = gate_regions
        self.competitive_gating = competitive_gating
        self.light_lr_schedule    = light_lr_schedule
        self.light_nr_weighting   = light_nr_weighting
        self.light_nr_weight_night = light_nr_weight_night
        self.light_nr_weight_rain  = light_nr_weight_rain
        self.no_R1 = bool(no_R1)
        self.no_R2 = bool(no_R2)
        self.depth_lambda   = depth_lambda
        self.gating_lambda  = gating_lambda
        self.lidar_conf     = lidar_conf
        self.hparams.batch_size = batch_size_per_device
        self.data_root      = data_root
        self.class_names    = class_names
        self.backbone_conf  = backbone_conf
        self.head_conf      = head_conf
        self.bda_aug_conf   = bda_aug_conf
        self.save_hyperparameters()
        self._val_ap_history = []

        self.model = BEVDepthLiDAR(
            self.backbone_conf,
            self.head_conf,
            self.lidar_conf,
            is_train_depth=True,
            use_lidar=use_lidar,
            use_cam=use_cam,
            use_gating=use_gating,
            gate_regions=gate_regions,
            competitive_gating=competitive_gating,
            cam_channels=camera_feature_channels,
            lidar_channels=lidar_feature_channels,
            fuse_layer_in_channels=fuse_layer_in_channels,
        )
        self.mode             = 'valid'
        self.downsample_factor = self.backbone_conf['downsample_factor']
        self.dbound            = self.backbone_conf['d_bound']
        self.depth_channels    = int((self.dbound[1] - self.dbound[0]) / self.dbound[2]) + 1
        self.look_back         = look_back
        self.look_forward      = look_forward
        self.map_calculator    = MAPCalculator()
        self.eval_split        = 'all' if eval_split is None else eval_split

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _scenario_weight_from_path(self, path: str) -> float:
        parts = [p.lower() for p in Path(path).parts]
        if 'night' in parts:
            return float(self.light_nr_weight_night)
        if 'rain' in parts:
            return float(self.light_nr_weight_rain)
        return 1.0

    def _batch_scenario_weight(self, img_metas) -> float:
        if not self.light_nr_weighting:
            return 1.0
        weights = [self._scenario_weight_from_path(m.get('path', '')) for m in img_metas]
        return float(sum(weights) / len(weights)) if weights else 1.0

    def _gate_aux_loss(self, gate_aux_losses):
        if not gate_aux_losses or self.gating_lambda <= 0:
            return 0.0
        parts = []
        if not self.no_R1:
            parts.append(gate_aux_losses['entropy_loss'])
        if not self.no_R2:
            parts.append(gate_aux_losses['load_balance_loss'])
        return sum(parts) if parts else 0.0

    def _num_workers(self) -> int:
        ws = getattr(self.trainer, 'world_size', 1) or 1 if self.trainer else 1
        return max(1, num_workers // ws) if ws > 1 else num_workers

    def forward(self, sweep_imgs, mats):
        return self.model(sweep_imgs, mats)

    # ------------------------------------------------------------------
    # Image / depth utilities
    # ------------------------------------------------------------------

    @torch.no_grad()
    def augment_images(self, images, depth_images, stage) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, n, c, h, w = images.shape
        if stage != 'train':
            return images, depth_images, np.zeros((b * s * n), dtype=bool)

        images       = images.view(b * s * n, c, h, w)
        depth_images = depth_images.permute(0, 3, 1, 2)
        flips = np.random.uniform(size=(b * s * n)) > 0.5
        images       = torch.stack([kornia.geometry.transform.hflip(img) if f else img for img, f in zip(images, flips)])
        images       = images.view(b, s, n, c, h, w)
        depth_images = torch.stack([kornia.geometry.transform.hflip(img) if f else img for img, f in zip(depth_images, flips)])
        depth_images = depth_images.permute(0, 2, 3, 1).contiguous()
        return images, depth_images, flips

    @torch.no_grad()
    def get_depth_labels(self, images, mats, pointclouds):
        depth_labels = []
        for bda_mat, cam_sweep_imgs, sweep_exts, sweep_intrs, pc in zip(
            mats['bda_mat'], images, mats['extrinsics'], mats['intrin_mats'], pointclouds
        ):
            for sweep_imgs, exts, intrs in zip(cam_sweep_imgs, sweep_exts, sweep_intrs):
                for ext, intr, img in zip(exts, intrs, sweep_imgs):
                    pc_body = pc.clone()
                    R = bda_mat[:3, :3].detach().cpu().float()
                    R_inv = torch.linalg.inv(R).to(pc_body.device)
                    pc_body[:, :3] = pc_body[:, :3] @ R_inv.T
                    depth_labels.append(self.get_depth_image(ext, img, intr, pc_body).unsqueeze(0))

        depth_labels = torch.stack(depth_labels).unsqueeze(1)
        B, S, C, _, H, W = images.shape
        depth_labels = depth_labels.reshape(B, S * C, H, W)
        return self.get_downsampled_gt_depth(depth_labels)

    @torch.no_grad()
    def get_depth_image(self, extrinsic, image, intrinsic, pointcloud):
        pts = torch.ones_like(pointcloud[:, 0:4])
        pts[:, 0:3] = pointcloud[:, 0:3]
        pts = extrinsic @ pts.T
        depths = pts[2, :]
        proj = intrinsic @ pts
        proj = proj / proj[2:3, :]
        mask = (
            (depths > 1.0)
            & (proj[0] > 1) & (proj[0] < image.shape[2] - 1)
            & (proj[1] > 1) & (proj[1] < image.shape[1] - 1)
        )
        proj   = proj[:, mask].to(torch.long)
        depths = depths[mask]
        depth_map = torch.zeros_like(image)[0]
        depth_map[proj[1], proj[0]] = depths
        return depth_map

    def get_depth_loss(self, depth_labels, depth_preds):
        depth_labels = depth_labels.view(-1, self.depth_channels)
        depth_preds  = depth_preds.permute(0, 2, 3, 1).contiguous().view(-1, self.depth_channels)
        fg_mask = torch.max(depth_labels, dim=1).values > 0.0
        with autocast(enabled=False):
            return F.binary_cross_entropy(
                depth_preds[fg_mask].clamp(1e-7, 1 - 1e-7),
                depth_labels[fg_mask],
                reduction='none',
            ).sum() / max(1.0, fg_mask.sum())

    def get_downsampled_gt_depth(self, gt_depths):
        B, N, H, W = gt_depths.shape
        gt_depths = gt_depths.view(
            B * N, H // self.downsample_factor, self.downsample_factor,
            W // self.downsample_factor, self.downsample_factor, 1,
        )
        gt_depths = gt_depths.permute(0, 1, 3, 5, 2, 4).contiguous()
        gt_depths = gt_depths.view(-1, self.downsample_factor ** 2)
        gt_depths = torch.min(
            torch.where(gt_depths == 0.0, 1e5 * torch.ones_like(gt_depths), gt_depths),
            dim=-1,
        ).values
        gt_depths = gt_depths.view(B * N, H // self.downsample_factor, W // self.downsample_factor)
        gt_depths = (gt_depths - (self.dbound[0] - self.dbound[2])) / self.dbound[2]
        gt_depths = torch.where(
            (gt_depths < self.depth_channels) & (gt_depths >= 0.0),
            gt_depths, torch.zeros_like(gt_depths),
        )
        return torch.nn.functional.one_hot(gt_depths.long(), num_classes=self.depth_channels).float()

    # ------------------------------------------------------------------
    # Train / eval steps
    # ------------------------------------------------------------------

    def _prepare_batch(self, batch, stage: str):
        sweep_imgs, mats, img_metas, pointclouds, gt_boxes, gt_labels = batch
        input_depth = depth_labels = None
        if self.use_cam:
            depth_labels = self.get_depth_labels(sweep_imgs, mats, pointclouds)
            sweep_imgs   = self.normalize_images(sweep_imgs)
            sweep_imgs, depth_labels, flipped = self.augment_images(sweep_imgs, depth_labels, stage)
            mats['flipped'] = flipped
            if self.depth_lambda > 0:
                input_depth = depth_labels.permute(0, 3, 1, 2)
            if len(depth_labels.shape) == 5:
                depth_labels = depth_labels[:, 0, ...]
        else:
            mats['flipped'] = torch.zeros(1, dtype=torch.bool)
        return sweep_imgs, mats, img_metas, pointclouds, gt_boxes, gt_labels, depth_labels, input_depth

    def training_step(self, batch, batch_idx):
        sweep_imgs, mats, img_metas, pointclouds, gt_boxes, gt_labels, depth_labels, input_depth = (
            self._prepare_batch(batch, 'train')
        )
        preds, depth_preds, _, _, gate_aux = self.model((sweep_imgs, pointclouds), mats, input_depth)
        det_loss, _ = self.get_targets_and_detection_loss(gt_boxes, gt_labels, preds)
        depth_loss  = self.get_depth_loss(depth_labels, depth_preds) if (self.use_cam and self.depth_lambda > 0) else 0.0
        gate_loss   = self._gate_aux_loss(gate_aux)
        loss = (det_loss + self.depth_lambda * depth_loss + self.gating_lambda * gate_loss) * self._batch_scenario_weight(img_metas)
        self.log('train_det_loss',   det_loss,   prog_bar=True,  sync_dist=True)
        self.log('train_depth_loss', depth_loss, prog_bar=True,  sync_dist=True)
        self.log('train_gate_loss',  gate_loss,  prog_bar=False, sync_dist=True)
        self.log('train_loss',       loss,       prog_bar=True,  sync_dist=True)
        return loss

    def eval_step(self, batch, batch_idx, prefix: str):
        sweep_imgs, mats, img_metas, pointclouds, gt_boxes, gt_labels, depth_labels, input_depth = (
            self._prepare_batch(batch, 'val')
        )
        preds, depth_preds, _, _, gate_aux = self.model((sweep_imgs, pointclouds), mats, input_depth)

        det_core = self.model.module if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) else self.model
        results     = det_core.get_bboxes(preds, img_metas)
        result_list = [[r[0].tensor.cpu().numpy(), r[1].cpu().numpy(), r[2].cpu().numpy()] for r in results]
        gt_list     = [[g.cpu().numpy(), l.cpu().numpy()] for g, l in zip(gt_boxes, gt_labels)]
        self.map_calculator.update(gt_list, result_list, [m['path'] for m in img_metas])

        if prefix == 'test':
            out = list(map(self.pred_dict_to_aimotive_dict, self.result_list_to_dict(result_list)))
            self.save_results(out, img_metas)

        det_loss, _ = self.get_targets_and_detection_loss(gt_boxes, gt_labels, preds)
        depth_loss  = self.get_depth_loss(depth_labels, depth_preds) if (self.use_cam and self.depth_lambda > 0) else 0.0
        gate_loss   = self._gate_aux_loss(gate_aux)
        loss = det_loss + self.depth_lambda * depth_loss + self.gating_lambda * gate_loss
        self.log(f'{prefix}_det_loss',   det_loss,   prog_bar=True,  sync_dist=True)
        self.log(f'{prefix}_depth_loss', depth_loss, prog_bar=True,  sync_dist=True)
        self.log(f'{prefix}_gate_loss',  gate_loss,  prog_bar=False, sync_dist=True)
        self.log(f'{prefix}_loss',       loss,       prog_bar=True,  sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        return self.eval_step(batch, batch_idx, 'val')

    def test_step(self, batch, batch_idx):
        return self.eval_step(batch, batch_idx, 'test')

    def predict_step(self, batch, batch_idx):
        sweep_imgs, mats, img_metas, pointclouds, *_ = batch
        if self.use_cam:
            depth_labels = self.get_depth_labels(sweep_imgs, mats, pointclouds)
            sweep_imgs   = self.normalize_images(sweep_imgs)
            sweep_imgs, depth_labels, flipped = self.augment_images(sweep_imgs, depth_labels, 'val')
            mats['flipped'] = flipped
            input_depth = depth_labels.permute(0, 3, 1, 2) if self.depth_lambda > 0 else None
        else:
            input_depth = None
            mats['flipped'] = torch.zeros(1, dtype=torch.bool)

        preds, _, _, _, _ = self.model((sweep_imgs, pointclouds), mats, input_depth)
        det_core  = self.model.module if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) else self.model
        results   = det_core.get_bboxes(preds, img_metas)
        result_list = [[r[0].tensor.cpu().numpy(), r[1].cpu().numpy(), r[2].cpu().numpy()] for r in results]
        out = list(map(self.pred_dict_to_aimotive_dict, self.result_list_to_dict(result_list)))
        self.save_results(out, img_metas)

    # ------------------------------------------------------------------
    # Eval epoch end
    # ------------------------------------------------------------------

    def on_validation_epoch_end(self):
        self._eval_end('val')

    def on_test_epoch_end(self):
        self._eval_end('test')

    def _scenario_metrics(self, gts, preds, img_names):
        metrics = {}
        for sc in ('highway', 'urban', 'night', 'rain'):
            calc = MAPCalculator()
            for g, p, n in zip(gts, preds, img_names):
                if sc in [part.lower() for part in Path(n).parts]:
                    calc.gts.append(g); calc.preds.append(p); calc.img_names.append(n)
            if len(calc) == 0:
                continue
            out = calc.compute_bev(iou_thr=0.3, x_range=point_cloud_range[3])
            for k in ('ap_auc', 'ap_interp'):
                if k in out:
                    metrics[f'{sc}_{k}'] = out[k]
        return metrics

    def _eval_end(self, prefix: str):
        distributed = (
            self.trainer is not None
            and getattr(self.trainer, 'world_size', 1) > 1
            and dist.is_available() and dist.is_initialized()
        )
        if distributed:
            world_size = self.trainer.world_size
            rank = self.trainer.global_rank
            bundle = (self.map_calculator.gts, self.map_calculator.preds, self.map_calculator.img_names)
            gathered = [None] * world_size
            dist.all_gather_object(gathered, bundle)
            if rank == 0:
                merged = MAPCalculator()
                for g, p, n in gathered:
                    merged.gts.extend(g); merged.preds.extend(p); merged.img_names.extend(n)
                eval_out     = merged.compute_bev(iou_thr=0.3, x_range=point_cloud_range[3])
                scenario_out = self._scenario_metrics(merged.gts, merged.preds, merged.img_names)
            else:
                eval_out = scenario_out = None
            payload = [eval_out, scenario_out]
            dist.broadcast_object_list(payload, src=0)
            eval_out, scenario_out = payload
            for k, v in eval_out.items():
                self.log(f'{prefix}_{k}', float(np.asarray(v).reshape(-1)[0]), prog_bar=True, sync_dist=False)
            for k, v in scenario_out.items():
                self.log(f'{prefix}_{k}', float(np.asarray(v).reshape(-1)[0]), prog_bar=False, sync_dist=False)
        else:
            eval_out     = self.map_calculator.compute_bev(iou_thr=0.3, x_range=point_cloud_range[3])
            scenario_out = self._scenario_metrics(
                self.map_calculator.gts, self.map_calculator.preds, self.map_calculator.img_names
            )
            for k, v in eval_out.items():
                self.log(f'{prefix}_{k}', v, prog_bar=True,  sync_dist=True)
            for k, v in scenario_out.items():
                self.log(f'{prefix}_{k}', v, prog_bar=False, sync_dist=True)

        if prefix == 'val':
            self._print_val_ap_row(eval_out, scenario_out)
        self.map_calculator.reset()

    def _print_val_ap_row(self, eval_out, scenario_out):
        if self.trainer and not getattr(self.trainer, 'is_global_zero', True):
            return
        def _fmt(k_auc, k_int):
            a = scenario_out.get(k_auc); b = scenario_out.get(k_int)
            if a is None or b is None:
                return '-'
            return f"{float(np.asarray(a).reshape(-1)[0])*100:.2f}/{float(np.asarray(b).reshape(-1)[0])*100:.2f}"
        epoch = (int(self.current_epoch) + 1) if self.current_epoch is not None else '?'
        row = (
            f"Epoch {epoch:>3} | "
            f"HW {_fmt('highway_ap_auc','highway_ap_interp')} | "
            f"UR {_fmt('urban_ap_auc','urban_ap_interp')} | "
            f"NI {_fmt('night_ap_auc','night_ap_interp')} | "
            f"RA {_fmt('rain_ap_auc','rain_ap_interp')}"
        )
        print(f"\n{row}\n")

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-7)
        if not self.light_lr_schedule:
            return [[optimizer], [MultiStepLR(optimizer, [19, 23])]]

        max_ep     = max(1, int(self.trainer.max_epochs) if self.trainer and self.trainer.max_epochs else 24)
        warmup_ep  = max(1, int(round(0.1 * max_ep)))
        remaining  = max_ep - warmup_ep
        eta_factor = max(learning_rate * 0.01, 1e-8) / learning_rate

        def lr_lambda(epoch):
            if epoch < warmup_ep:
                return max((epoch + 1) / warmup_ep, 1e-6)
            t = epoch - warmup_ep
            if remaining <= 1:
                return eta_factor
            return eta_factor + (1 - eta_factor) * 0.5 * (1 + math.cos(math.pi * t / (remaining - 1)))

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": LambdaLR(optimizer, lr_lambda), "interval": "epoch"}}

    # ------------------------------------------------------------------
    # Data loaders
    # ------------------------------------------------------------------

    def train_dataloader(self):
        ds = AiMotiveDataset(
            self.data_root, point_cloud_range, split='train',
            bda_aug_conf=bda_aug_conf, use_cam=self.use_cam,
            use_lidar=self.use_lidar, use_radar=self.use_radar,
            look_back=self.look_back, look_forward=self.look_forward,
        )
        return tdata.DataLoader(ds, batch_size=self.hparams.batch_size,
                                num_workers=self._num_workers(), shuffle=True,
                                collate_fn=collate_aim)

    def val_dataloader(self):
        ds = AiMotiveDataset(
            self.data_root, point_cloud_range, split='val',
            bda_aug_conf=bda_aug_conf, use_cam=self.use_cam,
            use_lidar=self.use_lidar, use_radar=self.use_radar,
            look_back=self.look_back, look_forward=self.look_forward,
            eval_odd=self.eval_split,
        )
        return tdata.DataLoader(ds, batch_size=self.hparams.batch_size,
                                num_workers=self._num_workers(), shuffle=False,
                                collate_fn=collate_aim)

    def test_dataloader(self):
        return self.val_dataloader()

    def predict_dataloader(self):
        return self.val_dataloader()

    # ------------------------------------------------------------------
    # Misc utilities
    # ------------------------------------------------------------------

    def normalize_images(self, sweep_imgs):
        return torchvision.transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )(sweep_imgs[:, :, :, :3, ...] / 255.)

    def get_targets_and_detection_loss(self, gt_boxes, gt_labels, preds):
        det_core = self.model.module if isinstance(self.model, torch.nn.parallel.DistributedDataParallel) else self.model
        targets      = det_core.get_targets(gt_boxes, gt_labels)
        det_loss     = det_core.loss(targets, preds)
        return det_loss, targets

    def result_list_to_dict(self, result_list):
        return [{'pred_boxes': r[0], 'pred_scores': r[1], 'pred_labels': r[2]} for r in result_list]

    def pred_dict_to_aimotive_dict(self, pred_dict):
        out = {'CapturedObjects': []}
        for box, score, cls in zip(pred_dict['pred_boxes'], pred_dict['pred_scores'], pred_dict['pred_labels']):
            quat = Rotation.from_euler('z', [box[6]], degrees=False).as_quat()
            out['CapturedObjects'].append({
                'BoundingBox3D Origin X': float(box[0]),
                'BoundingBox3D Origin Y': float(box[1]),
                'BoundingBox3D Origin Z': float(box[2]) + float(box[5]) / 2,
                'BoundingBox3D Extent X': float(box[3]),
                'BoundingBox3D Extent Y': float(box[4]),
                'BoundingBox3D Extent Z': float(box[5]),
                'BoundingBox3D Relative Velocity X': float(box[7]),
                'BoundingBox3D Relative Velocity Y': float(box[8]),
                'BoundingBox3D Relative Velocity Z': 0,
                'BoundingBox3D Orientation Quat X': float(quat[0][0]),
                'BoundingBox3D Orientation Quat Y': float(quat[0][1]),
                'BoundingBox3D Orientation Quat Z': float(quat[0][2]),
                'BoundingBox3D Orientation Quat W': float(quat[0][3]),
                'ObjectType': self.class_names[int(cls)],
                'Score': float(score),
            })
        return out

    def save_results(self, results, img_metas):
        for meta, result in zip(img_metas, results):
            save_path = meta['path'].replace(self.data_root, str(self.save_dir))
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(result, f)

    def inv_sigmoid(self, x):
        return -torch.log((1 / (x + 1e-8)) - 1)

    @staticmethod
    def add_model_specific_args(parent_parser):
        return parent_parser


# ----------------------------------------------------------------------
# Trainer factory
# ----------------------------------------------------------------------

def create_trainer(args: Namespace, use_custom_train_sampler: bool = False) -> pl.Trainer:
    if args.seed is not None:
        pl.seed_everything(args.seed)

    output_path = Path(out_path)
    output_path.mkdir(exist_ok=True, parents=True)
    model_save_path = output_path / 'checkpoints'

    logger = TensorBoardLogger(str(output_path), name=experiment_name)

    return pl.Trainer.from_argparse_args(
        args,
        callbacks=[
            EarlyStopping(monitor='val_det_loss', mode='min', patience=10),
            ModelCheckpoint(
                dirpath=str(model_save_path),
                filename='{epoch}',
                save_on_train_epoch_end=True,
                every_n_epochs=1,
                save_top_k=-1,
            ),
        ],
        default_root_dir=str(output_path),
        logger=logger,
        replace_sampler_ddp=True,
    )


# ----------------------------------------------------------------------
# CLI argument parsing
# ----------------------------------------------------------------------

def parse_arguments(argv=None):
    parent_parser = ArgumentParser(add_help=False)
    parent_parser = pl.Trainer.add_argparse_args(parent_parser)
    parent_parser.add_argument('--seed',      type=int, default=0)
    parent_parser.add_argument('--ckpt_path', type=str, default=None,
                                help='Resume / evaluate from checkpoint.')
    parent_parser.add_argument('--light',     dest='light_lr_schedule', action='store_true',
                                help='10%% warmup + cosine LR decay.')
    parent_parser.add_argument('--lightNR',   dest='lightNR', action='store_true',
                                help='Boost Night/Rain loss weight during training.')
    parent_parser.add_argument('--lightNR_weight', nargs='*', type=float, default=None, metavar='W',
                                help='Night/Rain loss weights. One value or two (night rain). Default: 1.3.')
    parent_parser.add_argument('--comp',      dest='competitive_gating', action='store_true',
                                help='Use competitive softmax gating instead of independent sigmoid.')
    parent_parser.add_argument('--noR1',      dest='no_R1', action='store_true',
                                help='Ablate entropy regularization.')
    parent_parser.add_argument('--noR2',      dest='no_R2', action='store_true',
                                help='Ablate load-balance regularization.')
    parser = BEVDepthLightningModel.add_model_specific_args(parent_parser)
    parser.set_defaults(
        deterministic=False,
        max_epochs=10,
        log_every_n_steps=50,
        accelerator='gpu',
        num_sanity_val_steps=2,
        benchmark=True,
        gradient_clip_val=2,
        **trainer_params,
    )
    return parser.parse_args(argv)


def main():
    args = parse_arguments(sys.argv[1:])
    args_dict = vars(args).copy()
    ck = args_dict.pop('ckpt_path', None) or ckpt_path or None
    light_lr_schedule = args_dict.pop('light_lr_schedule', False)
    light_nr_weighting = args_dict.pop('lightNR', False)
    _nr_w = args_dict.pop('lightNR_weight', None)
    if not _nr_w:
        light_nr_weight_night = light_nr_weight_rain = 1.3
    elif len(_nr_w) == 1:
        light_nr_weight_night = light_nr_weight_rain = float(_nr_w[0])
    elif len(_nr_w) == 2:
        light_nr_weight_night, light_nr_weight_rain = float(_nr_w[0]), float(_nr_w[1])
    else:
        raise ValueError('--lightNR_weight: pass 1 or 2 floats')

    model = BEVDepthLightningModel(
        light_lr_schedule=light_lr_schedule,
        light_nr_weighting=light_nr_weighting,
        light_nr_weight_night=light_nr_weight_night,
        light_nr_weight_rain=light_nr_weight_rain,
        **args_dict,
    )
    trainer_args = Namespace(**{
        k: v for k, v in vars(args).items()
        if k not in ('light_lr_schedule', 'lightNR', 'lightNR_weight',
                     'competitive_gating', 'no_R1', 'no_R2')
    })
    trainer = create_trainer(trainer_args, use_custom_train_sampler=light_nr_weighting)
    trainer.fit(model, ckpt_path=ck) if ck else trainer.fit(model)


if __name__ == '__main__':
    main()
