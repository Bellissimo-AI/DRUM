import os
import sys

sys.path.append("./")
import argparse
import numpy as np
import torch
import torch.utils.data as data
from pathlib import Path
from tqdm import tqdm

from exps.mm_training_aim import BEVDepthLightningModel
from dataset.src.aimotive_dataset import AiMotiveDataset, collate_aim
from exps.conf_aim import point_cloud_range, bda_aug_conf


def main(args):
    pl_model = BEVDepthLightningModel.load_from_checkpoint(
        args.ckpt_path, map_location="cuda"
    )
    pl_model.cuda()
    pl_model.eval()

    model = pl_model.model

    dataset = AiMotiveDataset(
        root_dir=args.data_root,
        pc_range=point_cloud_range,
        split=args.split,
        bda_aug_conf=bda_aug_conf,
        use_cam=pl_model.hparams.use_cam,
        use_lidar=pl_model.hparams.use_lidar,
        use_radar=pl_model.hparams.use_radar,
        look_back=pl_model.hparams.look_back,
        look_forward=pl_model.hparams.look_forward,
    )

    dataloader = data.DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=8,
        collate_fn=collate_aim,
        pin_memory=True,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in tqdm(dataloader):
            (sweep_imgs, mats, img_metas, pointclouds, _, _) = batch

            sweep_imgs = sweep_imgs.cuda()
            pointclouds = [pc.cuda() for pc in pointclouds]

            for key in mats:
                if isinstance(mats[key], torch.Tensor):
                    mats[key] = mats[key].cuda()
                elif isinstance(mats[key], list):
                    mats[key] = [
                        item.cuda() if isinstance(item, torch.Tensor) else item
                        for item in mats[key]
                    ]

            if pl_model.hparams.use_cam:
                depth_labels = pl_model.get_depth_labels(sweep_imgs, mats, pointclouds)
                sweep_imgs = pl_model.normalize_images(sweep_imgs)
                sweep_imgs, depth_labels, flipped = pl_model.augment_images(
                    sweep_imgs, depth_labels, "val"
                )
                mats["flipped"] = flipped
                input_depth = (
                    depth_labels.permute(0, 3, 1, 2)
                    if pl_model.pass_depth_labels
                    else None
                )
            else:
                input_depth = None

            _, _, lidar_bev_ret, cam_bev_ret = model(
                (sweep_imgs, pointclouds), mats, input_depth
            )

            file_path = img_metas[0]["path"]
            file_name = Path(file_path).stem
            out_file = save_dir / f"{file_name}.npz"

            save_dict = {}
            if lidar_bev_ret is not None:
                save_dict["lidar_bev"] = lidar_bev_ret.cpu().numpy()
            if cam_bev_ret is not None:
                save_dict["cam_bev"] = cam_bev_ret.cpu().numpy()

            np.savez(out_file, **save_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of dataset")
    parser.add_argument("--save_dir",type=str,required=True, help="Directory to save extracted features")
    parser.add_argument("--split", type=str, default="val", help="Dataset split to use (train/val)")
    args = parser.parse_args()

    main(args)
