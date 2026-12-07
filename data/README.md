# Data layout

The datasets are not distributed with this repository. Download them from the link in the main
[README](../README.md#data-preparation) and unpack them so that each dataset folder contains the files
listed below, with the repository root as the working directory.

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
