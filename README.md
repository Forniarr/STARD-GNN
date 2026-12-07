# STARD-GNN

Official implementation of **What Should Flow Where, and for Which Label? Reaction-Diffusion Learning for Multi-Label Node Classification** (AAAI-27).

STARD-GNN (**S**emantic-**T**opology **A**nisotropic **R**eaction-**D**iffusion **G**raph **N**eural **N**etwork) is a dual-channel framework for multi-label node classification. A semantic channel performs label-relevant, channel-wise reaction-diffusion on node attributes; an independent topological channel encodes multi-scale structural context with random-walk diffusion kernels. A label-wise attention module then fuses the two for prediction.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="STARD-GNN framework overview">
</p>

## Highlights

- **WHAT should flow — semantic reaction-diffusion.** Node attributes are projected into a low-rank semantic space and evolved with two operators: an anisotropy-gated diffusion `P(Z)` that lets each semantic channel decide how much message to accept from a neighbour, and a multi-well reaction `F(Z)` whose per-channel well centres pull representations toward a small number of stable phases. The two are combined as `Z_{t+1} = tanh(Z_t - α_t (Z_t - P(Z_t)) - β_t F(Z_t))`.
- **WHERE it should be understood — multi-scale topological diffusion.** A skip-gram embedding over random walks gives an initial structural representation, which is repeatedly diffused by row-normalised, distance-decayed walk kernels: `R_τ = (1-ρ) R_{τ-1} + ρ K̂_τ R_{τ-1}`. Resampling the walks at every layer keeps the kernel multi-scale instead of collapsing to one hop.
- **WHICH label it should serve — label-wise attention and fusion.** An attention MLP produces one `D`-dimensional mask per label from pooled semantic features. Label-specific embeddings go through per-label MLP heads, and a learned node-wise coefficient `η_i ∈ (0,1)` mixes the semantic logits with the shared topological logits.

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
├── ablation/
│   ├── wo_Disentangle.py    # w/o label-wise disentanglement
│   ├── wo_Reaction.py       # w/o multi-well reaction term
│   ├── wo_SemanticBranch.py # w/o the STAD semantic channel
│   └── wo_TopoBranch.py     # w/o the RWD topological channel
└── data/                    # datasets (not tracked, see data/README.md)
```

## Environment

Tested with Python 3.10 and PyTorch 2.x on a single NVIDIA GPU. CPU runs are possible but very slow for PPI and Delve.

```bash
conda create -n stard python=3.10 -y
conda activate stard

# install the PyTorch build that matches your CUDA version first, e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## Data preparation

The six benchmark datasets are not included in this repository (they total ~5 GB). Please download them from the link below and unpack so that the `data/` folder matches the layout described in [`data/README.md`](data/README.md).

> **Download:** `<TODO: Google Drive / Zenodo link>`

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

Scripts print Macro/Micro AP and AUC per epoch and the final mean ± std over runs.

```bash
# PCG, HumLoc, DBLP, BlogCatalog
python main.py --data pcg  --epochs 300 --runs 5
python main.py --data humloc --epochs 300 --runs 5
python main.py --data dblp --epochs 300 --runs 5
python main.py --data blogcatalog --epochs 300 --runs 5

# PPI (121 labels, long schedule)
python main_ppi.py --data ppi --epochs 10000 --runs 5

# Delve (1.2M nodes, chunked training)
python main_delve.py --data delve --epochs 300 --runs 3
```

Per-dataset defaults used in the paper:

| Setting | PCG / HumLoc / DBLP / BlogCatalog | PPI | Delve |
|---|---|---|---|
| epochs / runs | 300 / 5 | 10000 / 5 | 300 / 3 |
| lr / weight decay / dropout | 0.01 / 1e-4 / 0.7 | 0.005 / 1e-4 / 0.5 | 0.02 / 1e-4 / 0.5 |
| embedding dim `D` | 128 | 128 | 128 |
| RD steps `T` | 4 | 3 | 5 |
| semantic rank `r` | 64 | 64 | 32 |
| gradient threshold `K` / `α` / `β` | 2.5 / 0.9 / 0.0 | 2.0 / 0.8 / 0.0 | 2.0 / 0.8 / 0.0 |
| wells `M` / `τ` / init range | 3 / 0.25 / 1.5 | 4 / 0.25 / 1.0 | 5 / 0.1 / 1.5 |
| walk length / context / walks per node | 50 / 5 / 5 | 50 / 5 / 5 | 50 / 5 / 50 |
| topo layers `L` / `γ` / `ρ` | 4 / 0.3 / 0.2 | 3 / 0.5 / 0.3 | 6 / 0.5 / 0.3 |
| seed | 0 | 7 | 7 |

Everything is exposed as a CLI flag, so any row can be reproduced by overriding the corresponding argument (see `python main.py --help`). Sparsity regularisation `--sparse 0.001` and the per-label positive-class reweighting are used for all datasets.

Run artefacts:

- `data/rw_cache/` — cached random-walk embeddings and diffused topological representation (keyed by dataset, seed, `D`, and diffusion hyper-parameters). Delete a file to recompute it.
- `data/checkpoints/` — best checkpoint per run, selected on validation Macro-AUC + Macro-AP.
- `log/<dataset>.config` — the full argument dump of the last run.

## Ablation studies

```bash
python ablation/wo_SemanticBranch.py --data humloc    # w/o STAD
python ablation/wo_TopoBranch.py     --data humloc    # w/o RWD
python ablation/wo_Reaction.py       --data humloc    # w/o multi-well reaction
python ablation/wo_Disentangle.py    --data humloc    # w/o label-wise disentanglement
```

## Results

STARD-GNN on the six benchmarks (mean ± std over runs, %):

| Dataset | Ma-AUC | Mi-AUC | Ma-AP | Mi-AP |
|---|---|---|---|---|
| HumLoc | 80.11 ± 0.34 | 89.90 ± 0.09 | 34.27 ± 0.63 | 53.36 ± 0.53 |
| BlogCatalog | 76.93 ± 0.55 | 85.10 ± 0.24 | 22.71 ± 0.43 | 36.51 ± 0.34 |
| DBLP | 96.28 ± 0.16 | 96.49 ± 0.17 | 92.05 ± 0.18 | 93.38 ± 0.21 |
| PCG | 66.37 ± 0.51 | 73.63 ± 0.57 | 26.47 ± 0.75 | 32.03 ± 1.18 |
| PPI | 92.58 ± 0.51 | 93.51 ± 0.43 | 87.34 ± 0.96 | 88.39 ± 0.71 |
| Delve | 99.00 ± 0.04 | 99.38 ± 0.03 | 85.90 ± 0.26 | 94.18 ± 0.19 |

## Citation

```bibtex
@inproceedings{stardgnn2027,
  title     = {What Should Flow Where, and for Which Label? Reaction-Diffusion Learning for Multi-Label Node Classification},
  author    = {<TODO: author list>},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Contact

Questions about the code or the paper: `<TODO: email>`.

## Acknowledgement

The dataset splits and the baseline evaluation protocol follow prior work on multi-label node classification (HumLoc/PCG, CorGCN, LIP-MLNC). We thank the authors for releasing their data and code.
