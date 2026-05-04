# DRUM

**DRUM (Dense Reliability Utilization Module)** is an uncertainty-driven fusion framework for multi-modal bird’s-eye-view (BEV) perception. DRUM represents **spatially heterogeneous sensor reliability** with compact **region-level** latents and **projects** the estimated reliability into **dense spatial maps** for adaptive feature modulation—so that fusion can suppress unreliable cues under localized degradation while preserving complementary information across modalities.

**Architecture** (paper figure, e.g. `Figure~\ref{fig:drum_architecture}`):

![DRUM architecture](model_architecture/Model.png)

Vector / high-res source: [`model_architecture/Model.pdf`](model_architecture/Model.pdf)

The implementation builds on a BEVDepth-style pipeline: after reliability-aware fusion, the BEV representation is refined by a lightweight BEV network and fed to a **CenterPoint-style** detection head for **3D object detection**.

---

## Method (summary)

We denote BEV features from \(M\) modalities as \(\{X^m\}_{m=1}^{M}\), where \(X^m \in \mathbb{R}^{C \times H \times W}\). The goal is a fused map \(X^f\) that remains robust when sensors degrade **locally** in space. DRUM estimates, for each BEV location \(i\) and modality \(m\), a dense reliability \(G^m_i \in [0,1]\) that gates \(X^m\) before fusion.

DRUM has three components:

1. **Adaptive Region Assignment (ARA)** — Softly partitions the BEV into \(R\) **latent reliability regions** (not hand-crafted). For efficiency, assignment is computed on a **downsampled** BEV grid with stride \(s_g\) (we use \(s_g=2\)) and upsampled for dense modulation.  
   - Concatenate multi-modal BEV features, pool to \(X^{cat}_{lr}\), embed with \(Z=\phi(X^{cat}_{lr})\).  
   - Learnable region queries \(\{q_r\}_{r=1}^{R}\) define prototypical reliability modes.  
   - Temperature-scaled cosine similarity \(s_{i,r}=\langle \bar{z}_i,\bar{q}_r\rangle/\tau\) yields soft weights \(A_{i,r}=\mathrm{softmax}_r(s_{i,r})\) (we use \(\tau=0.2\), clamped for stability).  
   - **Entropy** and **balance** regularizers \(\mathcal{L}_{ent}\), \(\mathcal{L}_{bal}\) avoid collapsed or unused regions (target entropy scaled by \(\alpha=0.6\) relative to \(\log R\)).

2. **Region-wise Feature Aggregation (RFA)** — Pools each modality’s low-res BEV map \(X^m_{lr}\) into region descriptors \(F_r^m\) using normalized assignment weights \(\tilde{A}_{i,r}\). Each \(F_r^m \in \mathbb{R}^{C_m}\) summarizes evidence inside a shared latent region while remaining **modality-specific**.

3. **Shared Gating Network (SGN)** — For each region \(r\), forms \(h_r=\mathrm{Concat}(F_r^1,\ldots,F_r^M,q_r)\) and predicts **channel-wise** gates \(g_r^m=\sigma(\mathrm{MLP}_m(h_r))\).  
   - **Non-competitive gating**: sigmoid gates per modality (not softmax competition), so **multiple modalities can be jointly down-weighted**—matching real settings where all sensors degrade together.  
   - Dense reliability maps mix region gates with assignments: \(G_{lr,i}^m=\sum_r A_{i,r} g_r^m\), then upsample to \(G^m\) on the full BEV grid.  
   - Fusion: \(X^f = \psi\big(\sum_m T_m(X^m \odot G^m)\big)\) with \(3\times3\) convolutions for \(T_m\) and \(\psi\).

**Training objective:**

\[
\mathcal{L} = \mathcal{L}_{task} + \lambda_{ent}\mathcal{L}_{ent} + \lambda_{bal}\mathcal{L}_{bal}.
\]

---

## Dataset

Download and prepare the **aiMotive multimodal dataset** from the official repository:

- https://github.com/aimotive/aimotive_dataset

Point `data_root` in `exps/configs/drum.py` (default: `./data`) to your local dataset root after unpacking.

---

## Environment setup

Recommended **conda** environment (Python 3.8, PyTorch 1.9 + CUDA 11.1, OpenMMLab stack):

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

# If dependency resolution fails on an old pip:
python -m pip install pip==24.0

pip install -r requirements.txt
python setup.py develop   # builds the voxel_pooling CUDA extension
```

Adjust CUDA/PyTorch wheels if your cluster uses a different CUDA toolkit; the versions above match the original BEVDepth / MMDet3D-era stack this codebase targets.

---

## Training

```bash
torchrun --nproc_per_node=4 exps/training.py
```

Optional flags:

- `--light` — 10% linear warmup + cosine LR decay  
- `--lightNR` — up-weight Night/Rain loss; `--lightNR_weight 1.5 1.3` for custom weights  
- `--comp` — competitive (softmax) modality gating (ablation; default DRUM uses **non-competitive** SGN)  
- `--noR1` / `--noR2` — ablate entropy / load-balance regularization  
- `--ckpt_path /path/to.ckpt` — resume from checkpoint  

---

## Evaluation

```bash
torchrun --nproc_per_node=4 exps/eval.py --ckpt_path /path/to.ckpt
```

---

## Inference

```bash
python exps/inference.py --ckpt_path /path/to.ckpt
```
