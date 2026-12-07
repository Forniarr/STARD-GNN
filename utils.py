import os
import torch
from scipy.sparse.linalg import eigsh
import pandas as pd
import numpy as np
from sklearn.preprocessing import Normalizer
import scipy.sparse as sp
import networkx as nx
from blog_feat_gen import compute_full_blog_feat, subtract_one
import json

_ROOT = os.path.dirname(os.path.abspath(__file__))



class EarlyStopper(object):
    def __init__(self, num_trials, save_path, save_graph_path, batch_idx_path):
        self.num_trials = num_trials
        self.trial_counter = 0
        self.best_micro_ap = 0.0
        self.best_macro_ap = 0.0
        self.best_micro_auc = 0.0
        self.best_macro_auc = 0.0
        self.save_path = save_path
        self.save_graph_path = save_graph_path
        self.batch_idx_path = batch_idx_path

    def is_continuable(self, model, mp_graph, batch_idx, eval_macro_ap, eval_micro_ap, eval_macro_auc, eval_micro_auc):
        if eval_macro_auc + eval_macro_ap > self.best_macro_auc + self.best_macro_ap:
            self.best_macro_ap = eval_macro_ap
            self.best_micro_ap = eval_micro_ap
            self.best_macro_auc = eval_macro_auc
            self.best_micro_auc = eval_micro_auc
            self.trial_counter = 0
            torch.save(model.state_dict(), self.save_path)
            torch.save(mp_graph, self.save_graph_path)
            torch.save(batch_idx, self.batch_idx_path)
            return True
        elif self.trial_counter + 1 < self.num_trials:
            self.trial_counter += 1
            return True
        else:
            self.trial_counter = 0
            return False


def graph_process(graph, to_bidirect=True, self_loop=True):
    edge_index = graph['edge_index']
    num_nodes = graph['feat'].size(0)

    if to_bidirect:
        rev = edge_index[[1, 0], :]
        edge_index = torch.cat([edge_index, rev], dim=1)

    if self_loop:
        loops = torch.arange(num_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
        edge_index = torch.cat([edge_index, loops], dim=1)

    edge_T = edge_index.t()
    edge_unique = torch.unique(edge_T, dim=0)
    edge_index = edge_unique.t()

    return {'edge_index': edge_index, 'feat': graph['feat'], 'label': graph['label']}


def load_blogcatalog():
    data_dir = os.path.join(_ROOT, 'data', 'blogcatalog')
    total_nodes = pd.read_csv(os.path.join(data_dir, 'nodes.csv'), header=None).max()[0]
    total_classes = pd.read_csv(os.path.join(data_dir, 'groups.csv'), header=None).max()[0]
    node_belong = pd.read_csv(
        os.path.join(data_dir, 'group-edges.csv'),
        header=None,
        delimiter=',',
        names=['node', 'group'],
    )
    label_matrix = np.zeros((total_nodes, total_classes), dtype=int)
    for index, row in node_belong.iterrows():
        i = row[0] - 1
        c = row[1] - 1
        label_matrix[i, c] = 1

    blog_edge = pd.read_csv(
        os.path.join(data_dir, 'edges.csv'),
        delimiter=',',
        header=None,
        names=['src', 'dst'],
    )
    blog_edge = blog_edge.apply(subtract_one)
    src = blog_edge['src'].to_numpy()
    dst = blog_edge['dst'].to_numpy()
    edge_index = torch.LongTensor(np.vstack((src, dst)))

    feat_cache = os.path.join(data_dir, 'features_structural.pt')
    if os.path.exists(feat_cache):
        feat = torch.load(feat_cache, weights_only=False).float()
    else:
        feat = compute_full_blog_feat(total_nodes, src, dst, feat_cache)
    return {'edge_index': edge_index, 'feat': feat, 'label': torch.LongTensor(label_matrix)}


def load_pcg():
    data_dir = os.path.join(_ROOT, 'data', 'pcg')
    label_data_df = pd.read_csv(os.path.join(data_dir, 'labels.csv'), header=None, delimiter=',')
    label_data = label_data_df.values
    feat_data_df = pd.read_csv(os.path.join(data_dir, 'features.csv'), header=None, delimiter=',')
    feat_data = feat_data_df.values
    pcg_edge = pd.read_csv(os.path.join(data_dir, 'edges_undir.csv'), header=None, delimiter=',', names=['src', 'dst'])
    src = pcg_edge['src'].to_numpy()
    dst = pcg_edge['dst'].to_numpy()
    edge_index = torch.LongTensor(np.vstack((src, dst)))
    return {'edge_index': edge_index, 'feat': torch.FloatTensor(feat_data), 'label': torch.LongTensor(label_data)}


def load_humloc():
    data_dir = os.path.join(_ROOT, 'data', 'humloc')
    label_data_df = pd.read_csv(os.path.join(data_dir, 'labels.csv'), header=None, delimiter=',')
    label_data = label_data_df.values
    feat_data_df = pd.read_csv(os.path.join(data_dir, 'features.csv'), header=None, delimiter=',')
    feat_data = feat_data_df.values
    humloc_edge = pd.read_csv(os.path.join(data_dir, 'edge_list.csv'), header=0, delimiter=',')
    src = humloc_edge['prot1'].to_numpy().astype('int64')
    dst = humloc_edge['prot2'].to_numpy().astype('int64')
    edge_index = torch.LongTensor(np.vstack((src, dst)))
    return {'edge_index': edge_index, 'feat': torch.FloatTensor(feat_data), 'label': torch.LongTensor(label_data)}


def load_eukloc():
    data_dir = os.path.join(_ROOT, 'data', 'eukloc')
    label_data_df = pd.read_csv(os.path.join(data_dir, 'labels.csv'), header=None, delimiter=',')
    label_data = label_data_df.values
    feat_data_df = pd.read_csv(os.path.join(data_dir, 'features.csv'), header=None, delimiter=',')
    feat_data = feat_data_df.values
    eukloc_edge = pd.read_csv(os.path.join(data_dir, 'edge_list.csv'), header=0, delimiter=',')
    src = eukloc_edge['prot1'].to_numpy().astype('int64')
    dst = eukloc_edge['prot2'].to_numpy().astype('int64')
    edge_index = torch.LongTensor(np.vstack((src, dst)))
    return {'edge_index': edge_index, 'feat': torch.FloatTensor(feat_data), 'label': torch.LongTensor(label_data)}



def load_dblp():
    data_dir = os.path.join(_ROOT, 'data', 'dblp')

    feat = torch.tensor(
        np.loadtxt(os.path.join(data_dir, 'features.txt'), delimiter=',', dtype=np.float32)
    )
    label = torch.tensor(
        np.loadtxt(os.path.join(data_dir, 'labels.txt'), delimiter=',', dtype=np.float32)
    )
    edges = np.loadtxt(os.path.join(data_dir, 'dblp.edgelist'), delimiter='\t', dtype=np.int64)
    src = edges[:, 0]
    dst = edges[:, 1]
    edge_index = torch.LongTensor(np.vstack((src, dst)))

    return {'edge_index': edge_index, 'feat': feat, 'label': label}


def load_ppi():
    data_dir = os.path.join(_ROOT, 'data', 'ppi')
    feats = np.load(os.path.join(data_dir, 'feats.npy'))
    class_map = json.load(open(os.path.join(data_dir, 'class_map.json'), 'r'))
    label_mat = np.zeros((feats.shape[0], len(list(class_map["0"]))), dtype=int)
    for k, v in class_map.items():
        label_mat[int(k)] = list(v)

    adj_full = sp.load_npz(os.path.join(data_dir, 'adj_full.npz'))
    adj_coo = adj_full.tocoo()
    src = adj_coo.row.astype(np.int64)
    dst = adj_coo.col.astype(np.int64)
    edge_index = torch.LongTensor(np.vstack((src, dst)))
    return {'edge_index': edge_index, 'feat': torch.FloatTensor(feats), 'label': torch.LongTensor(label_mat)}


def load_ppi_subset():
    data_dir = os.path.join(_ROOT, 'data', 'ppi_subset')
    feats = np.load(os.path.join(data_dir, 'feats.npy'))
    class_map = json.load(open(os.path.join(data_dir, 'class_map.json'), 'r'))
    label_mat = np.zeros((feats.shape[0], len(list(class_map["0"]))), dtype=int)
    for k, v in class_map.items():
        label_mat[int(k)] = list(v)

    adj_full = sp.load_npz(os.path.join(data_dir, 'adj_full.npz'))
    adj_coo = adj_full.tocoo()
    src = adj_coo.row.astype(np.int64)
    dst = adj_coo.col.astype(np.int64)
    edge_index = torch.LongTensor(np.vstack((src, dst)))
    return {'edge_index': edge_index, 'feat': torch.FloatTensor(feats), 'label': torch.LongTensor(label_mat)}


def load_delve():
    data_dir = os.path.join(_ROOT, 'data', 'delve')
    edge_index = torch.load(os.path.join(data_dir, 'edge_index.pt'), weights_only=True)
    feats = torch.load(os.path.join(data_dir, 'feats.pt'), weights_only=True).float()
    labels = torch.load(os.path.join(data_dir, 'labels.pt'), weights_only=True)
    return {'edge_index': edge_index, 'feat': feats, 'label': labels}


def load_yelp():
    data_dir = os.path.join(_ROOT, 'data', 'yelp')
    edge_index = torch.load(os.path.join(data_dir, 'edge_index.pt'), weights_only=True)
    feats = torch.load(os.path.join(data_dir, 'feats.pt'), weights_only=True).float()
    labels = torch.load(os.path.join(data_dir, 'labels.pt'), weights_only=True)
    return {'edge_index': edge_index, 'feat': feats, 'label': labels}


def load_data(dataset: str):
    _loaders = {
        'blogcatalog':                load_blogcatalog,
        'pcg':                        load_pcg,
        'humloc':                     load_humloc,
        'eukloc':                     load_eukloc,
        'dblp':                       load_dblp,
        'ppi':                        load_ppi,
        'ppi_subset':                 load_ppi_subset,
        'delve':                      load_delve,
        'yelp':                       load_yelp,
    }
    dataset_lower = dataset.lower()
    if dataset_lower not in _loaders:
        raise ValueError(f"Unknown dataset '{dataset}'. "
                         f"Available: {list(_loaders.keys())}")
    g = _loaders[dataset_lower]()
    g = graph_process(g)
    return g


def load_mask(dataset: str, runs: int, num_nodes: int):
    dataset_lower = dataset.lower()

    if dataset_lower == 'blogcatalog':
        path = os.path.join(_ROOT, 'data', 'blogcatalog', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    elif dataset_lower == 'pcg':
        path = os.path.join(_ROOT, 'data', 'pcg', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    elif dataset_lower == 'dblp':
        path = os.path.join(_ROOT, 'data', 'dblp', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    elif dataset_lower == 'eukloc':
        path = os.path.join(_ROOT, 'data', 'eukloc')
        split_pt = os.path.join(path, 'split.pt')
    elif dataset_lower == 'humloc':
        path = os.path.join(_ROOT, 'data', 'humloc')
        split_pt = os.path.join(path, 'split.pt')
    elif dataset_lower == 'ppi':
        path = os.path.join(_ROOT, 'data', 'ppi', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    elif dataset_lower == 'ppi_subset':
        path = os.path.join(_ROOT, 'data', 'ppi_subset', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    elif dataset_lower == 'delve':
        path = os.path.join(_ROOT, 'data', 'delve', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    elif dataset_lower == 'yelp':
        path = os.path.join(_ROOT, 'data', 'yelp', 'split_6-2-2')
        split_pt = os.path.join(path, f'split_{runs%3}.pt')
    else:
        raise ValueError(f"Unknown dataset '{dataset}' for load_mask.")

    split = torch.load(split_pt, weights_only=False)
    train_idx = split['train_mask']
    val_idx = split['val_mask']
    test_idx = split['test_mask']
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    return train_mask, val_mask, test_mask
