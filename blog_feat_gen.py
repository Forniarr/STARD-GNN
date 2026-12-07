import os
import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import networkx as nx
from sklearn.preprocessing import Normalizer
import pandas as pd

def subtract_one(x):
    return x - 1

def _power_iteration_pagerank(adj_csr, alpha=0.85, max_iter=100, tol=1e-8):
    num_nodes = adj_csr.shape[0]
    degree = np.asarray(adj_csr.sum(axis=1)).ravel().astype(np.float64)
    degree[degree == 0] = 1.0
    transition = sp.diags(1.0 / degree) @ adj_csr

    rank = np.full(num_nodes, 1.0 / num_nodes, dtype=np.float64)
    teleport = np.full(num_nodes, (1.0 - alpha) / num_nodes, dtype=np.float64)
    for _ in range(max_iter):
        next_rank = alpha * (transition.T @ rank) + teleport
        if np.linalg.norm(next_rank - rank, ord=1) < tol:
            rank = next_rank
            break
        rank = next_rank
    return rank

def _spectral_positional_features(adj_csr, pos_dim=16, seed=0):
    num_nodes = adj_csr.shape[0]
    k = min(max(1, pos_dim), max(1, num_nodes - 2))
    degree = np.asarray(adj_csr.sum(axis=1)).ravel().clip(min=1.0)
    norm = sp.diags(np.power(degree, -0.5))
    norm_adj = norm @ adj_csr @ norm

    v0 = np.random.RandomState(seed).rand(num_nodes).astype(np.float64)
    eig_vals, eig_vecs = eigsh(norm_adj.astype(np.float64), k=k, which='LA', v0=v0)
    order = np.argsort(-eig_vals)
    eig_vecs = eig_vecs[:, order]

    for j in range(eig_vecs.shape[1]):
        anchor = np.argmax(np.abs(eig_vecs[:, j]))
        if eig_vecs[anchor, j] < 0:
            eig_vecs[:, j] *= -1.0

    pos_feat = Normalizer().fit_transform(eig_vecs)
    if k < pos_dim:
        pos_feat = np.pad(pos_feat, ((0, 0), (0, pos_dim - k)), mode='constant')
    return pos_feat.astype(np.float32)

def compute_full_blog_feat(total_nodes, src, dst, cache_path):
    undirected_src = np.concatenate([src, dst])
    undirected_dst = np.concatenate([dst, src])
    edge_weight = np.ones_like(undirected_src, dtype=np.float32)
    adj_csr = sp.csr_matrix(
        (edge_weight, (undirected_src, undirected_dst)),
        shape=(total_nodes, total_nodes),
        dtype=np.float32,
    )
    adj_csr.data[:] = 1.0
    adj_csr.eliminate_zeros()

    degrees = np.asarray(adj_csr.sum(axis=1)).ravel().astype(np.float32)
    log_degree = np.log1p(degrees)
    degree_norm = degrees / max(float(degrees.max()), 1.0)

    pagerank = _power_iteration_pagerank(adj_csr).astype(np.float32)

    if hasattr(nx, 'from_scipy_sparse_array'):
        graph_nx = nx.from_scipy_sparse_array(adj_csr, create_using=nx.Graph)
    else:
        graph_nx = nx.from_scipy_sparse_matrix(adj_csr, create_using=nx.Graph)
    clustering = np.array(list(nx.clustering(graph_nx).values()), dtype=np.float32)
    core_number = np.array(list(nx.core_number(graph_nx).values()), dtype=np.float32)
    avg_neighbor_degree = np.array(list(nx.average_neighbor_degree(graph_nx).values()), dtype=np.float32)

    scalar_feat = np.stack([
        degree_norm, log_degree, pagerank, clustering, core_number, avg_neighbor_degree
    ], axis=1)
    mean = scalar_feat.mean(axis=0, keepdims=True)
    std = scalar_feat.std(axis=0, keepdims=True) + 1e-8
    scalar_feat = (scalar_feat - mean) / std

    pos_feat = _spectral_positional_features(adj_csr, pos_dim=16, seed=0)
    feat = np.concatenate([scalar_feat, pos_feat], axis=1).astype(np.float32)

    torch.save(torch.from_numpy(feat), cache_path)
    return torch.from_numpy(feat)

def main():
    data_dir = "./data/blogcatalog"
    cache_file = os.path.join(data_dir, "features_structural.pt")

    # Check if cached features already exist to avoid recomputation
    if os.path.exists(cache_file):
        print(f"Cached found at {cache_file}")
        return

    # Read raw edges and node count
    nodes_csv = pd.read_csv(os.path.join(data_dir, 'nodes.csv'), header=None)
    total_nodes = int(nodes_csv.max()[0])

    edge_csv = pd.read_csv(os.path.join(data_dir, 'edges.csv'), header=None, names=['src', 'dst'])
    edge_csv = edge_csv.apply(subtract_one)
    src = edge_csv['src'].to_numpy()
    dst = edge_csv['dst'].to_numpy()

    compute_full_blog_feat(total_nodes, src, dst, cache_file)
    print("Feature generation complete!")

if __name__ == "__main__":
    main()