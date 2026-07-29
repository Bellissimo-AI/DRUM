# DRUM

**DRUM (Dense Reliability Utilization Module)** is a reliability-aware fusion module for multi-modal bird's-eye-view (BEV) 3D object detection.

DRUM improves robustness when camera and LiDAR reliability varies spatially. Instead of using a single global fusion weight, DRUM estimates **dense region-level reliability maps** and uses them to modulate camera and LiDAR BEV features before fusion. This allows the model to suppress unreliable local evidence while preserving useful information from reliable regions.

<p align="center">
  <img src="model_architecture/Model.png" width="900">
</p>

<p align="center">
  <b>Overview of DRUM.</b>
</p>

The implementation follows a BEVDepth-style pipeline. After reliability-aware fusion, the fused BEV representation is refined by a lightweight BEV network and passed to a CenterPoint-style detection head for 3D object detection.

---

## Highlights

- **Dense reliability-aware fusion** for camera-LiDAR BEV perception.
- **Adaptive Region Assignment (ARA)** to discover latent reliability regions without hand-crafted partitions.
- **Region-wise Feature Aggregation (RFA)** to summarize modality-specific evidence inside each reliability region.
- **Shared Gating Network (SGN)** to predict non-competitive sigmoid gates for each modality.
- Strong robustness under adverse weather, controlled sensor degradation, and long-range sparsity.

---

## Method Summary

Given BEV features from multiple modalities, DRUM estimates a dense reliability map for each modality and uses it to modulate the corresponding BEV feature before fusion.

For camera and LiDAR features, DRUM performs the following steps.

### 1. Adaptive Region Assignment

DRUM partitions the BEV space into a small number of latent reliability regions.

Instead of using fixed spatial grids, DRUM learns region prototypes and softly assigns each BEV location to these regions. The assignment is computed on a downsampled BEV grid for efficiency and then upsampled for dense modulation.

This produces an assignment map:

```text
A[i, r]
```

where `i` is a BEV location and `r` is a latent reliability region.

The assignment map indicates how strongly each BEV location belongs to each reliability region.

### 2. Region-wise Feature Aggregation

For each modality, DRUM aggregates BEV features within each reliability region.

This produces modality-specific region descriptors:

```text
F[r, camera], F[r, lidar]
```

Each descriptor summarizes the evidence of one modality inside a learned reliability region.

### 3. Shared Gating Network

DRUM predicts reliability gates for each modality and each region.

Unlike softmax-based competitive fusion, DRUM uses independent sigmoid gates. Therefore, camera and LiDAR are not forced to compete with each other. Both modalities can be trusted, suppressed, or partially used depending on local reliability.

The region-level gates are projected back to dense BEV reliability maps:

```text
G[i, camera], G[i, lidar]
```

Finally, each modality feature is modulated by its reliability map before fusion:

```text
camera_feature = camera_feature * camera_reliability
lidar_feature  = lidar_feature  * lidar_reliability
```

The modulated features are then fused and passed to the detection head.

---

## Training Objective

DRUM is trained with the standard detection loss and two regularization terms for stable region assignment:

```text
L_total = L_task + lambda_ent * L_ent + lambda_bal * L_bal
```

where:

- `L_task` is the 3D object detection loss.
- `L_ent` encourages confident region assignment.
- `L_bal` prevents collapse by encouraging balanced region usage.

---

## Experimental Results

We evaluate DRUM on the aiMotive dataset under three robustness-oriented settings:

- Diverse driving scenarios
- Controlled corner cases
- Distant object detection beyond 75 m

Metrics are reported as:

```text
all-point AP / 11-point AP
```

### Main Results on aiMotive

| Setting | BEVFusion | HyperDUM | DRUM (Ours) | Gain over HyperDUM |
| --- | ---: | ---: | ---: | ---: |
| Diverse scenarios | 65.67 / 64.79 | 66.70 / 66.00 | **69.13 / 67.60** | **+2.43 / +1.60** |
| Corner cases | 63.79 / 62.75 | 65.16 / 64.62 | **68.58 / 67.33** | **+3.42 / +2.71** |
| Distant scenarios >75 m | 45.84 / 46.87 | 46.52 / 48.27 | **52.20 / 52.68** | **+5.68 / +4.41** |

DRUM consistently improves robustness across diverse driving scenes, controlled sensor corruptions, and long-range detection scenarios. The gains are especially large in distant scenarios, where sparse LiDAR returns and reduced visual resolution make reliable fusion more challenging.

### Key Observations

DRUM shows strong improvements in scenarios where sensor reliability is spatially uneven.

In diverse driving scenarios, DRUM improves the mean performance over HyperDUM by 2.43 all-point AP and 1.60 11-point AP.

In controlled corner cases, DRUM improves over HyperDUM by 3.42 all-point AP and 2.71 11-point AP, showing robustness against both camera-side and LiDAR-side degradation.

In distant scenarios beyond 75 m, DRUM improves over HyperDUM by 5.68 all-point AP and 4.41 11-point AP, demonstrating strong robustness under long-range sparsity.

These results suggest that dense reliability-aware modulation is particularly effective when sensor evidence becomes uneven across space.

---

## Dataset

Download and prepare the aiMotive multimodal dataset from the official repository:

https://github.com/aimotive/aimotive_dataset

After downloading and unpacking the dataset, set `data_root` in:

```text
exps/configs/drum.py
```

The default path is:

```text
./data
```

---

## Environment Setup

We recommend using a conda environment with Python 3.8, PyTorch 1.9, CUDA 11.1, and the OpenMMLab stack used by BEVDepth / MMDet3D-era codebases.

```bash
conda create --name drum python=3.8 -y
conda activate drum

pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html

pip install -U openmim
mim install mmcv-full==1.6.2
mim install mmsegmentation==0.28.0
mim install mmdet==2.25.1
pip install mmdet3d==1.0.0.rc4

# If dependency resolution fails on a recent pip version:
python -m pip install pip==24.0

pip install -r requirements.txt
python setup.py develop
```

The final command builds the CUDA extension used for voxel pooling.

If your environment uses a different CUDA toolkit, adjust the PyTorch and torchvision wheels accordingly.

---

## Training

```bash
torchrun --nproc_per_node=4 exps/training.py
```

The default training setup uses:

- 10% linear warmup based on max_epochs
- cosine learning-rate decay
- non-competitive sigmoid gating
- entropy regularization
- load-balance regularization

To resume training, set `ckpt_path` in:

```text
exps/configs/drum.py
```

Additional training options follow PyTorch Lightning trainer arguments, such as `max_epochs` and `devices`.

---

## Evaluation

```bash
torchrun --nproc_per_node=4 exps/eval.py --ckpt_path /path/to/checkpoint.ckpt
```

---

## Inference

```bash
python exps/inference.py --ckpt_path /path/to/checkpoint.ckpt
```

---

## License

This repository is released under the **Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)**;
see [`LICENSE`](LICENSE). You may share and adapt the code for **non-commercial**
research purposes with attribution, and any derivative work must be shared under
the same license.

The code builds on third-party projects with their own licenses:

- **BEVDepth** (detection pipeline) — MIT License, © 2022 Megvii-BaseDetection.
- **aiMotive dataset dev-kit** (code under `dataset/src/`) — CC BY-NC-SA 4.0, © aiMotive.

Because the `dataset/src/` code is licensed under the NonCommercial, ShareAlike
CC BY-NC-SA 4.0, the repository as a whole follows the same terms. Full
third-party notices are in [`NOTICE`](NOTICE).
