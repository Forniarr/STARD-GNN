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

The code was developed with Python 3.9 and PyTorch 2.x on a single RTX 4090. Packages and version requirements:

| Package | Version |
|---------|---------|
| torch | >= 2.0 |
| torch-geometric | >= 2.3 |
| numpy | >= 1.23 |
| scipy | >= 1.9 |
| scikit-learn | >= 1.2 |
| pandas | >= 1.5 |
| networkx | >= 2.8 |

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

Scripts print Macro/Micro AP and AUC on validation and test, and report the mean ± std over runs.

```bash
python main.py --data humloc --epochs 300 --runs 5
```

`main_ppi.py` and `main_delve.py` run PPI and Delve with the same interface. All hyperparameters are command-line flags; defaults live in each script.

## Citation

```bibtex
@inproceedings{stardgnn2027,
  title     = {What Should Flow Where, and for Which Label? Reaction-Diffusion Learning for Multi-Label Node Classification},
  author    = {Liangru Chen and Tianqi Zhao and Xu Lin and Xiaofan Li and Meng Li and Haipeng Dai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
