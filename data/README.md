# Data layout

The datasets are not distributed with this repository. Download them from the link in the main
[README](../README.md#data-preparation) and unpack them so that the tree below exists, with the
repository root as the working directory.

```
data/
├── blogcatalog/
│   ├── nodes.csv
│   ├── groups.csv
│   ├── group-edges.csv
│   ├── edges.csv
│   └── split_6-2-2/split_{0,1,2}.pt
├── pcg/
│   ├── labels.csv
│   ├── features.csv
│   ├── edges_undir.csv
│   └── split_6-2-2/split_{0,1,2}.pt
├── humloc/
│   ├── labels.csv
│   ├── features.csv
│   ├── edge_list.csv
│   └── split.pt
├── dblp/
│   ├── features.txt
│   ├── labels.txt
│   ├── dblp.edgelist
│   └── split_6-2-2/split_{0,1,2}.pt
├── ppi/
│   ├── feats.npy
│   ├── class_map.json
│   ├── adj_full.npz
│   └── split_6-2-2/split_{0,1,2}.pt
└── delve/
    ├── feats.pt
    ├── labels.pt
    ├── edge_index.pt
    └── split_6-2-2/split_{0,1,2}.pt
```

## File formats

| File | Content |
|---|---|
| `edges.csv`, `edges_undir.csv` | `src,dst` integer pairs, no header, **0-indexed** |
| `group-edges.csv` (BlogCatalog) | `node,group` integer pairs, no header, **1-indexed** (shifted by the loader) |
| `nodes.csv`, `groups.csv` (BlogCatalog) | single column of 1-indexed node / group ids |
| `edge_list.csv` (HumLoc) | CSV with header `prot1,prot2`, 0-indexed |
| `features.csv`, `features.txt` | rows = nodes in id order, comma-separated float features |
| `labels.csv`, `labels.txt` | rows = nodes in id order, comma-separated binary labels |
| `dblp.edgelist` | tab-separated `src\tdst`, 0-indexed |
| `ppi/feats.npy` | `float32` array of shape `[N, 50]` |
| `ppi/class_map.json` | `{node_id: [0/1 per class]}`, 121 classes |
| `ppi/adj_full.npz` | scipy sparse adjacency |
| `delve/*.pt` | `feats` `[N, 300]`, `labels` `[N, 20]`, `edge_index` `[2, E]` |

## Split files

Every split file is a `torch.save`d dict with three index tensors:

```python
{'train_mask': LongTensor, 'val_mask': LongTensor, 'test_mask': LongTensor}
```

`utils.load_mask` converts them into boolean node masks. Datasets with `split_{0,1,2}.pt` rotate over
the three files as `split_{run % 3}.pt`, so `--runs 5` reuses splits 0, 1, 2, 0, 1; HumLoc has a single
fixed `split.pt`.

## Generated files

These are written by the code and can be deleted at any time; they are not part of the download.

- `data/blogcatalog/features_structural.pt` — 22-dim structural features, rebuilt from the edge list if missing.
- `data/rw_cache/rw_<dataset>_seed<seed>_D<D>` — skip-gram random-walk embedding.
- `data/rw_cache/topo_<dataset>_seed<seed>_D<D>_L<L>_g<gamma>_r<rho>` — diffused topological representation.
- `data/checkpoints/` — best model per run.
