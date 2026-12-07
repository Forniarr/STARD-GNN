# STARD-GNN

Official implementation of **What Should Flow Where, and for Which Label? Reaction-Diffusion Learning for Multi-Label Node Classification** (AAAI-27).

STARD-GNN (**S**emantic-**T**opology **A**nisotropic **R**eaction-**D**iffusion **G**raph **N**eural **N**etwork) is a dual-channel framework for multi-label node classification. A semantic channel performs label-relevant, channel-wise reaction-diffusion on node attributes; an independent topological channel encodes multi-scale structural context with random-walk diffusion kernels. A label-wise attention module then fuses the two for prediction.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="STARD-GNN framework overview">
</p>
## Repository structure

```
.
├── main.py                  # training/eval entry for PCG, HumLoc, DBLP, BlogCatalog
├── main_ppi.py              # entry for PPI (long schedule, AMP on, seed 7)
├── main_delve.py            # entry for Delve (memory-chunked variant)
├── model.py                 # STAD encoder, random-walk embedding, topo diffusion, fusion model
├── model_delve.py           # chunked version of model.py for the 1.2M-node Delve graph
├── utils.py                 # dataset loaders, 6:2:2 split loading, early stopper
├── blog_feat_gen.py         # structural feature generation for BlogCatalog (cached)
└── data/                    # datasets (not tracked, see data/README.md)
```

## Environment

The code was developed with Python 3.9 and PyTorch 2.x on a single RTX 4090; a CPU-only PyTorch build also runs the small graphs. Packages and version requirements:

| Package | Version | Used for |
|---------|---------|----------|
| Python | >= 3.9 | |
| torch | >= 2.0 | tensors, autograd, AMP |
| torch-geometric | >= 2.3 | `Data` container for the graph |
| numpy | >= 1.23 | array ops |
| scipy | >= 1.9 | sparse adjacency, `eigsh` for spectral features |
| scikit-learn | >= 1.2 | AP / AUC, feature normalisation |
| pandas | >= 1.5 | CSV data loaders |
| networkx | >= 2.8 | BlogCatalog structural features |

Install the PyTorch build that matches your CUDA version first, then the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or your CUDA build
pip install -r requirements.txt
```

## Data preparation

The six benchmark datasets are not included in this repository. Please download the archive below and unzip it at the repository root so that the `data/` folder matches the layout described in [`data/README.md`](data/README.md).

> **Download:** [STARD-GNN-data.zip (Google Drive)](https://drive.google.com/file/d/1U2Qr_YJ0MocSyoesjdpO2VOM9mnwnMY8/view?usp=drive_link)

| Dataset | # Nodes | # Edges | # Features | # Classes |
|---------|---------|---------|------------|-----------|
| HumLoc | 3,106 | 18,496 | 32 | 14 |
| BlogCatalog | 10,312 | 333,982 | 22 | 39 |
| DBLP | 28,702 | 68,335 | 300 | 4 |
| PCG | 3,233 | 37,351 | 32 | 15 |
| PPI | 14,755 | 225,270 | 50 | 121 |
| Delve | 1,229,280 | 4,322,275 | 300 | 20 |

All datasets use a 6:2:2 train/validation/test split. BlogCatalog features are structural descriptors (degree statistics, PageRank, clustering, core number, spectral positional encodings) computed on the fly from the edge list by `blog_feat_gen.py` and cached as `data/blogcatalog/features_structural.pt`.

## Training

`main.py` is the entry point for PCG, HumLoc, DBLP and BlogCatalog (`main_ppi.py` and `main_delve.py` are the PPI and Delve variants). Every hyperparameter is a command-line flag; the command below reproduces our HumLoc setting.

```bash
python main.py --data humloc \
  --epochs 300 --runs 5 --seed 7 \
  --lr 0.02 --weight_decay 1e-4 --dropout 0.7 \
  --D 128 --r 64 --K 2.5 --alpha 0.9 --beta 0.0 \
  --num-steps 4 --num-wells 3 --tau 0.25 --well-range 2.0 \
  --num-diff-layers 3 --gamma 0.5 --rho 0.3 \
  --sparse 0.001 --amp 0 \
  --walk-length 50 --context-size 5 --walks-per-node 5 \
  --num-neg 5 --rw-epoch 20 --rw-lr 0.001 --rw-batch-size 4096
```

Optimisation and schedule:

| Flag | Value | Meaning |
|------|-------|---------|
| `--epochs` | 300 | maximum training epochs, evaluated every 20 |
| `--runs` | 5 | runs averaged for the reported mean ± std |
| `--seed` | 7 | base seed; run `i` uses `seed + i` and split `i mod 3` |
| `--lr` | 0.02 | Adam learning rate |
| `--weight_decay` | 1e-4 | Adam weight decay |
| `--dropout` | 0.7 | dropout in the encoder and classifier |
| `--sparse` | 0.001 | weight of the sparsity regulariser on `Q` |
| `--amp` | 0 | mixed precision off (`1` to enable) |

Model:

| Flag | Value | Meaning |
|------|-------|---------|
| `--D` | 128 | embedding dimension for the topological channel |
| `--r` | 64 | semantic rank `r` of the low-rank STAD factorisation |
| `--K` | 2.5 | gradient threshold `K` of the multi-well potential |
| `--alpha` | 0.9 | initial diffusion coefficient |
| `--beta` | 0.0 | initial reaction coefficient |
| `--num-steps` | 4 | reaction-diffusion steps `T` on the semantic channel |
| `--num-wells` | 3 | number of wells `M` |
| `--tau` | 0.25 | well temperature `τ` |
| `--well-range` | 2.0 | well initialisation range |
| `--num-diff-layers` | 3 | multi-scale diffusion layers `L` on the topological channel |
| `--gamma` | 0.5 | distance decay `γ` of the walk kernel |
| `--rho` | 0.3 | step size `ρ` of the iterative diffusion `R_τ` |

Random-walk embedding (trained once, then cached):

| Flag | Value | Meaning |
|------|-------|---------|
| `--walk-length` | 50 | nodes per walk |
| `--context-size` | 5 | skip-gram window |
| `--walks-per-node` | 5 | walks sampled per node |
| `--num-neg` | 5 | negative samples per pair |
| `--rw-epoch` | 20 | epochs for the walk embedding |
| `--rw-lr` | 0.001 | learning rate for the walk embedding |
| `--rw-batch-size` | 4096 | pairs per batch |
| `--rw-cache-dir` | `./data/rw_cache` | where walk embeddings and `R_τ` are cached |

Training uses `BCEWithLogits` with `pos_weight` per label (computed on the training split and clamped to `[1, 5]`), plus the sparsity term. Evaluation runs every 20 epochs on the validation split, and training stops after 2 evaluations without improvement in `Macro AUC + Macro AP`; the best checkpoint is kept in `./data/checkpoints/`.

Per epoch the script prints Macro/Micro AP and AUC on validation and test, and finishes with the mean ± std over runs. The final configuration is written to `log/<dataset>.config`.

## Citation

```bibtex
@inproceedings{stardgnn2027,
  title     = {What Should Flow Where, and for Which Label? Reaction-Diffusion Learning for Multi-Label Node Classification},
  author    = {Liangru Chen and Tianqi Zhao and Xu Lin and Xiaofan Li and Meng Li and Haipeng Dai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
