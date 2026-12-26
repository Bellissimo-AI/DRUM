<div align="center">

# DRUM: Dense Reliability Utilization Module<br>for Robust Autonomous Driving Perception

**Junhyung Kim<sup>1</sup>, Mingu Kang<sup>2</sup>, YunSeok Choi<sup>1,&dagger;</sup>**

<sup>1</sup>Sungkyunkwan University &nbsp;&nbsp; <sup>2</sup>Seoul National University
<br><sup>&dagger;</sup>Corresponding author

**AAAI 2027**

<a href="https://bellissimo-ai.github.io/DRUM-page/"><img src="https://img.shields.io/badge/Project-Page-1f72ff?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2612.24207"><img src="https://img.shields.io/badge/arXiv-2612.24207-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv:2612.24207"></a>
<a href="https://arxiv.org/pdf/2612.24207"><img src="https://img.shields.io/badge/Paper-PDF-4b4b4b?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey?style=for-the-badge" alt="License"></a>

[**Project Page**](https://bellissimo-ai.github.io/DRUM-page/) &nbsp;|&nbsp; [**arXiv**](https://arxiv.org/abs/2612.24207) &nbsp;|&nbsp; [**Paper**](https://arxiv.org/pdf/2612.24207) &nbsp;|&nbsp; [**BibTeX**](#citation)

</div>

<p align="center">
  <img src="assets/overview.png" width="100%">
</p>

> **TL;DR.** DRUM learns *where* each sensor can be trusted. It groups the BEV space into latent reliability regions, estimates an independent (non-competitive) gate for camera and LiDAR in each region, and projects the gates back to dense BEV maps that modulate each modality before fusion.

---

## News

- **[2026.12]** DRUM has been accepted to **AAAI 2027**. The paper is available on [arXiv](https://arxiv.org/abs/2612.24207) ([PDF](https://arxiv.org/pdf/2612.24207)).
- **[2026.05]** The DRUM code has been released.

---

## Abstract

Robust autonomous driving perception requires effective LiDAR-camera fusion to understand complex driving scenes. However, existing Bird's-Eye View (BEV) fusion methods often combine modalities without considering the region-dependent reliability of each sensor. This design limits robustness against camera and LiDAR degradation caused by occlusion, visual corruption, adverse weather, and long-range sparsity. To overcome this limitation, we propose **DRUM (Dense Reliability Utilization Module)**, a reliability-aware BEV fusion framework that modulates each modality according to how informative it is in different parts of a scene. Rather than using a fixed fusion rule, DRUM learns a spatially varying gating signal from camera and LiDAR features that responds to local sensor degradation, strengthening informative regions and suppressing degraded observations. This enables the fused representation to adapt to local sensor quality. DRUM achieves state-of-the-art performance on aiMotive across diverse scenarios, controlled corner cases, and long-range detection, and further generalizes to nuScenes with competitive accuracy while maintaining efficient fusion-module overhead. Controlled degradation experiments further show that the learned gates respond selectively to the degraded modality.

---

## Highlights

- **Dense, region-level reliability.** Reliability is estimated per latent BEV region and projected back to a dense map, instead of a single global fusion weight.
- **Non-competitive gating.** Independent sigmoid gates let camera and LiDAR be trusted, suppressed, or *both* suppressed where neither is informative.
- **Lightweight.** Adds only 0.93M parameters on aiMotive, and has the lowest end-to-end latency among the compared methods on both aiMotive and nuScenes.
- **Verified gates.** The learned gates fall selectively for the degraded modality, and follow the degraded location within a scene.

---

## Method

Given camera and LiDAR BEV features, DRUM estimates a dense reliability map for each modality in three steps.

| Step | Module | What it does |
| :---: | --- | --- |
| **1** | **ARA** — Adaptive Region Assignment | Softly assigns every BEV location to a small set of learned latent reliability regions (no hand-crafted partitions). |
| **2** | **RFA** — Region-wise Feature Aggregation | Pools camera and LiDAR evidence inside each region into modality-specific region descriptors. |
| **3** | **SGN** — Shared Gating Network | Predicts an independent sigmoid gate per modality and region, then projects the gates back to dense BEV reliability maps. |

Each modality is modulated by its own map before fusion:

```text
camera_feature = camera_feature * G_camera
lidar_feature  = lidar_feature  * G_lidar
```

DRUM is trained with the detection loss and two regularizers for stable region assignment:

```text
L_total = L_task + lambda_ent * L_ent + lambda_bal * L_bal
```

`L_ent` encourages confident region assignment, and `L_bal` prevents region collapse by encouraging balanced region usage.

The implementation follows a BEVDepth-style pipeline. After reliability-aware fusion, the fused BEV representation is refined by a lightweight BEV network and passed to a CenterPoint-style detection head.

---

## Results

### aiMotive

All-point AP / 11-point AP. *Overall* is computed over predictions pooled across all four scenarios; corner cases report the mean over the four corruption types.

| Setting | BEVFusion | HyperDUM | **DRUM (Ours)** | Gain over HyperDUM |
| --- | :---: | :---: | :---: | :---: |
| Diverse scenarios (Overall) | 65.7 / 64.8 | 66.7 / 66.0 | **69.1 / 67.6** | **+2.4 / +1.6** |
| Corner cases (Mean of MB, OE, UE, LF) | 63.8 / 62.8 | 65.2 / 64.6 | **68.6 / 67.3** | **+3.4 / +2.7** |
| Long range > 75 m (Overall) | 45.8 / 46.9 | 46.5 / 48.3 | **52.2 / 52.7** | **+5.7 / +4.4** |

All aiMotive results are averaged over three random seeds. The gains are largest at long range and in rain (+17.1 all-point AP at > 75 m in rain), where sensor evidence is most uneven across space.

### nuScenes (val)

| Method | mAP | NDS |
| --- | :---: | :---: |
| BEVFusion (reported) | 68.5 | 71.4 |
| BEVFusion (retrained under our protocol) | 69.2 | 71.9 |
| HyperDUM (same protocol) | 67.8 | 71.0 |
| **DRUM (Ours)** | **70.9** | **72.9** |

### Efficiency

End-to-end latency on one RTX 3090, batch size 1, FP32.

| Dataset | Method | ΔParams | Latency (ms) |
| --- | --- | :---: | :---: |
| aiMotive | LDU | 44.04M | 136.6 |
| | HyperDUM | 1.15M | 134.6 |
| | **DRUM (Ours)** | **0.93M** | **121.2** |
| nuScenes | DeepInteraction | 1.006M | 555.6 |
| | SparseFusion | 0.361M | 238.1 |
| | GAFusion | 9.301M | 450.1 |
| | **DRUM (Ours)** | 1.393M | **232.0** |

---

## Do the Gates Track Sensor Degradation?

<p align="center">
  <img src="assets/gate_response.png" width="85%">
</p>

Holding the scene fixed and increasing only the corruption severity, the gate of the **degraded** modality drops (camera: 0.49 &rarr; 0.17 under blur; LiDAR: 0.505 &rarr; 0.438 under fog), while the gate of the **intact** modality stays flat (dashed). When only part of the camera view is blurred, DRUM suppresses the camera gate by 47% inside the blurred region versus 2% outside, and loses only 0.8 AP in that region (BEVFusion: 3.3).

---

## Visualization

**Reliability maps.** Red: camera gate > LiDAR gate; blue: the opposite. At night (left) the camera is trusted only where the scene is lit; in the urban scene (right) motion-blurred vegetation and the far lane are assigned to LiDAR.

<p align="center">
  <img src="assets/reliability_map.jpg" width="100%">
</p>

**Qualitative comparison** under rain, night, and LiDAR sparsity (Ground Truth / BEVFusion / HyperDUM / DRUM).

<p align="center">
  <img src="assets/qualitative.jpg" width="100%">
</p>

**Diverse driving scenarios** (highway, urban, night, rain).

<p align="center">
  <img src="assets/scenarios.jpg" width="100%">
</p>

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

## Citation

If you find DRUM useful in your research, please cite:

```bibtex
@inproceedings{kim2027drum,
  title     = {DRUM: Dense Reliability Utilization Module for Robust Autonomous Driving Perception},
  author    = {Kim, Junhyung and Kang, Mingu and Choi, YunSeok},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## Acknowledgements

This codebase builds on [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth) and the [aiMotive dataset dev-kit](https://github.com/aimotive/aimotive_dataset). We thank the authors for releasing their code.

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
