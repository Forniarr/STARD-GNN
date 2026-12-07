import sys, os
_srcdir = os.path.dirname(os.path.abspath(__file__))
_root = os.path.join(_srcdir, '..')
sys.path.insert(0, _root)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import argparse
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

import utils
from model_ppi import (WeightMLP, PerLabelClassifier,
                       RandomWalk, IterativeTopoDiffusion)


class PlainGCNEncoder(nn.Module):
    """Simple 2-layer GCN encoder (no RD, no orthogonal Q, no multi-well)."""
    def __init__(self, in_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, out_channels)
        self.conv2 = GCNConv(out_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = self.norm(x)
        x = self.dropout(x)
        return x


class GCNTopoModel(nn.Module):
    """Feature channel (plain GCN) + topology channel (RWD), mixed."""
    def __init__(self, in_channels, num_classes, D,
                 edge_index, R_topo_init,
                 freeze_topo=True, dropout=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.D = D

        self.node_encoder = PlainGCNEncoder(in_channels, D, dropout)
        self.R_topo = nn.Parameter(R_topo_init, requires_grad=not freeze_topo)

        self.weight_mlp = WeightMLP(D, num_classes)
        self.classifier = PerLabelClassifier(num_classes, D)
        self.shared_classifier = nn.Linear(D, num_classes)
        self.logit_mix = nn.Sequential(
            nn.Linear(D, D // 4),
            nn.ReLU(),
            nn.Linear(D // 4, 1),
            nn.Sigmoid(),
        )
        self.register_buffer('node_edge_index', edge_index)

    def forward(self, x, edge_index=None, train_mask=None):
        if edge_index is None:
            edge_index = self.node_edge_index
        H_feat = self.node_encoder(x, edge_index)
        W = self.weight_mlp(H_feat, mask=train_mask)
        self.weight = W
        disentangled = H_feat.unsqueeze(1) * W.unsqueeze(0)
        y_hat_feat = self.classifier(disentangled)
        y_hat_topo = self.shared_classifier(self.R_topo)
        eta = self.logit_mix(H_feat)
        logits = (1.0 - eta) * y_hat_feat + eta * y_hat_topo
        return logits

    def loss_sparse(self, weight):
        return weight.abs().mean()


def get_args():
    p = argparse.ArgumentParser(description='Ablation: w/o STAD')
    p.add_argument('--data',            type=str,   default='humloc')
    p.add_argument('--epochs',          type=int,   default=300)
    p.add_argument('--lr',              type=float, default=0.02)
    p.add_argument('--weight_decay',    type=float, default=1e-4)
    p.add_argument('--dropout',         type=float, default=0.7)
    p.add_argument('--runs',            type=int,   default=5)
    p.add_argument('--D',               type=int,   default=128)
    p.add_argument('--sparse',          type=float, default=0.001)
    p.add_argument('--seed',            type=int,   default=42)
    # RW args
    p.add_argument('--rw-cache-dir',    type=str,   default='./data/rw_cache')
    p.add_argument('--walk-length',     type=int,   default=50)
    p.add_argument('--context-size',    type=int,   default=5)
    p.add_argument('--walks-per-node',  type=int,   default=5)
    p.add_argument('--num-neg',         type=int,   default=5)
    p.add_argument('--rw-epoch',        type=int,   default=20)
    p.add_argument('--rw-lr',           type=float, default=0.001)
    p.add_argument('--rw-batch-size',   type=int,   default=4096)
    p.add_argument('--rw-max-pairs',    type=int,   default=0)
    # Topo diffusion
    p.add_argument('--num-diff-layers', type=int,   default=3)
    p.add_argument('--gamma',           type=float, default=0.5)
    p.add_argument('--rho',             type=float, default=0.3)
    p.add_argument('--amp',             type=int,   default=0)
    return p.parse_args()


def set_global_seed(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, 'cuda') and hasattr(torch.backends.cuda, 'matmul'):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, 'use_deterministic_algorithms'):
        torch.use_deterministic_algorithms(True, warn_only=True)


def train(model, data, optimizer, args, train_mask, scaler=None):
    model.train()
    optimizer.zero_grad()
    with torch.cuda.amp.autocast(enabled=bool(args.amp)):
        logits = model(data.x, data.edge_index, train_mask=train_mask)
        pos_sample = data.y[train_mask].sum(dim=0)
        weight = (data.y[train_mask].shape[0] - pos_sample) / (pos_sample + 1)
        weight = torch.clamp(weight, min=1, max=5).to(device)
        main_loss = F.binary_cross_entropy_with_logits(
            logits[train_mask], data.y[train_mask], pos_weight=weight)
        sparse_loss = model.loss_sparse(model.weight)
        loss = main_loss + sparse_loss * args.sparse
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask, args):
    model.eval()
    with torch.cuda.amp.autocast(enabled=bool(args.amp)):
        logits = model(data.x, data.edge_index)
    probs = torch.sigmoid(logits[mask]).cpu().numpy()
    labels = data.y[mask].cpu().numpy()
    ap_list, auc_list = [], []
    for i in range(labels.shape[1]):
        yt = labels[:, i]
        if len(np.unique(yt)) < 2:
            continue
        ap_list.append(average_precision_score(yt, probs[:, i]))
        auc_list.append(roc_auc_score(yt, probs[:, i]))
    ma_ap  = np.mean(ap_list) if ap_list else 0.0
    ma_auc = np.mean(auc_list) if auc_list else 0.0
    mi_ap  = average_precision_score(labels.flatten(), probs.flatten())
    mi_auc = roc_auc_score(labels.flatten(), probs.flatten())
    return ma_ap, ma_auc, mi_ap, mi_auc


@torch.no_grad()
def evaluate_both(model, data, val_mask, test_mask, args):
    model.eval()
    with torch.cuda.amp.autocast(enabled=bool(args.amp)):
        logits = model(data.x, data.edge_index)
    def _compute(mask):
        probs = torch.sigmoid(logits[mask]).cpu().numpy()
        labels = data.y[mask].cpu().numpy()
        ap_list, auc_list = [], []
        for i in range(labels.shape[1]):
            yt = labels[:, i]
            if len(np.unique(yt)) < 2:
                continue
            ap_list.append(average_precision_score(yt, probs[:, i]))
            auc_list.append(roc_auc_score(yt, probs[:, i]))
        ma_ap  = np.mean(ap_list) if ap_list else 0.0
        ma_auc = np.mean(auc_list) if auc_list else 0.0
        mi_ap  = average_precision_score(labels.flatten(), probs.flatten())
        mi_auc = roc_auc_score(labels.flatten(), probs.flatten())
        return ma_ap, ma_auc, mi_ap, mi_auc
    return (*_compute(val_mask), *_compute(test_mask))


def train_rw_emb(graph, N, D, device, walk_length, context_size,
                 walks_per_node, num_neg, epochs, lr, batch_size, seed,
                 max_pairs=0):
    rw_model = RandomWalk(N, D, walk_length, context_size,
                          walks_per_node, seed).to(device)
    walks_tensor = rw_model.generate_walks(graph, device=device)
    centers, contexts = rw_model.build_pairs_gpu(
        walks_tensor, device,
        max_pairs=max_pairs if max_pairs > 0 else None)
    del walks_tensor
    optimizer = torch.optim.Adam(rw_model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    rw_model.train()
    total = centers.size(0)
    neg_buf = torch.empty(batch_size, num_neg, dtype=torch.long, device=device)
    for epoch in range(epochs):
        total_loss = 0.0
        perm = torch.randperm(total, device=device)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            idx = perm[start:end]
            b = end - start
            pos_u, pos_v = centers[idx], contexts[idx]
            neg_v = neg_buf[:b]
            neg_v.random_(0, N)
            optimizer.zero_grad()
            u = rw_model.embedding(pos_u)
            pos_score = (u * rw_model.embedding(pos_v)).sum(-1)
            pos_loss = loss_fn(pos_score, torch.ones_like(pos_score))
            neg_score = (u.unsqueeze(1) * rw_model.embedding(neg_v)).sum(-1)
            neg_loss = loss_fn(neg_score, torch.zeros_like(neg_score))
            loss = pos_loss + neg_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epochs <= 5 or (epoch + 1) % 5 == 0:
            print(f"  RW epoch {epoch+1:2d} | loss: {total_loss:.4f}")
    return rw_model.embedding.weight.detach().cpu()


def _rw_cache_path(cache_dir, dataset, seed, D):
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"rw_{dataset}_seed{seed}_D{D}")


def get_or_train_rw_emb(graph, N, D, device, dataset, walk_length,
                        context_size, walks_per_node, num_neg,
                        epochs, lr, batch_size, seed, cache_dir,
                        max_pairs=0):
    path = _rw_cache_path(cache_dir, dataset, seed, D)
    if os.path.exists(path):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        cached = payload.get('embedding') if isinstance(payload, dict) else payload
        if isinstance(cached, torch.Tensor) and cached.shape == (N, D):
            print("=" * 30)
            print(f"Loaded RW cache: {path}")
            print("=" * 30)
            return cached.float()
    R_0 = train_rw_emb(graph, N, D, device, walk_length, context_size,
                       walks_per_node, num_neg, epochs, lr, batch_size,
                       seed, max_pairs)
    payload = {'embedding': R_0.cpu(), 'meta': {'dataset': dataset, 'seed': seed, 'D': D}}
    torch.save(payload, path)
    print(f"  RW emb saved: {path}")
    return R_0


if __name__ == '__main__':
    args = get_args()
    set_global_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.chdir(_root)
    g = utils.load_data(args.data)
    data = Data(x=g['feat'].float(), y=g['label'].float(),
                edge_index=g['edge_index'])
    data = data.to(device)
    N, K, d_in = data.x.size(0), data.y.size(1), data.x.size(1)

    print("=" * 50)
    print(f"[wo STAD] {args.data}: N={N}  F={d_in}  K={K}  D={args.D}")

    R_0 = get_or_train_rw_emb(
        graph=data, N=N, D=args.D, device=device, dataset=args.data,
        walk_length=args.walk_length, context_size=args.context_size,
        walks_per_node=args.walks_per_node, num_neg=args.num_neg,
        epochs=args.rw_epoch, lr=args.rw_lr, batch_size=args.rw_batch_size,
        seed=args.seed, cache_dir=args.rw_cache_dir,
        max_pairs=args.rw_max_pairs)

    topo_cache = os.path.join(
        args.rw_cache_dir,
        f"topo_{args.data}_seed{args.seed}_D{args.D}"
        f"_L{args.num_diff_layers}_g{args.gamma}_r{args.rho}")
    R_0_gpu = R_0.to(device)
    if os.path.exists(topo_cache):
        R_topo = torch.load(topo_cache, map_location='cpu', weights_only=True)
        print(f"  Loaded topo cache: {topo_cache}")
    else:
        diffuser = IterativeTopoDiffusion(
            args.num_diff_layers, N, args.D, args.walk_length,
            args.walks_per_node, args.gamma, args.seed, rho=args.rho,
        ).to(device)
        R_topo = diffuser(R_0_gpu, data.edge_index).cpu()
        torch.save(R_topo, topo_cache)
        print(f"  Topo diffusion done; cached: {topo_cache}")
    print(f"  R_topo shape: {list(R_topo.shape)}")
    print("=" * 50)

    all_ap, all_auc, all_miap, all_miauc = [], [], [], []

    for run in range(args.runs):
        print("=" * 50)
        print(f"Run {run+1}/{args.runs}")
        set_global_seed(args.seed + run)
        train_mask, val_mask, test_mask = utils.load_mask(
            args.data, runs=run, num_nodes=N)
        train_mask = train_mask.to(device)
        val_mask   = val_mask.to(device)
        test_mask  = test_mask.to(device)

        model = GCNTopoModel(
            in_channels=d_in, num_classes=K, D=args.D,
            edge_index=data.edge_index, R_topo_init=R_topo,
            freeze_topo=True, dropout=args.dropout,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp)) \
            if device.type == 'cuda' else None

        save_path = f'./checkpoints/woSTAD_{args.data}_run{run}.pt'
        os.makedirs('./checkpoints', exist_ok=True)

        best_val_ap, best_test = 0.0, None
        patience, counter = 50, 0

        for epoch in range(1, args.epochs + 1):
            loss = train(model, data, optimizer, args, train_mask, scaler)
            if epoch % 100 == 0 or epoch == 1:
                val_ap, val_auc, val_miap, val_miauc, \
                    test_ap, test_auc, test_miap, test_miauc = \
                    evaluate_both(model, data, val_mask, test_mask, args)
                print(f'  Epoch {epoch:04d} | Loss: {loss:.4f} '
                      f'| Val AP: {val_ap:.4f} | Val AUC: {val_auc:.4f}'
                      f'| Test AP: {test_ap:.4f} | Test AUC: {test_auc:.4f}'
                      f'| Test mAP: {test_miap:.4f} | Test mAUC: {test_miauc:.4f}')
                if val_miap > best_val_ap:
                    best_val_ap = val_miap
                    best_test = (test_ap, test_auc, test_miap, test_miauc)
                    torch.save(model.state_dict(), save_path)
                    counter = 0
                else:
                    counter += 1
                if counter >= patience:
                    print(f"  Early stop at epoch {epoch}")
                    break

        model.load_state_dict(torch.load(save_path, map_location=device))
        t_ap, t_auc, t_map, t_mauc = best_test or evaluate(model, data, test_mask, args)
        print(f'  => Test AP: {t_ap:.4f} | Test AUC: {t_auc:.4f} '
              f'| Test mAP: {t_map:.4f} | Test mAUC: {t_mauc:.4f}')

        all_ap.append(t_ap); all_auc.append(t_auc)
        all_miap.append(t_map); all_miauc.append(t_mauc)

    print("=" * 50)
    print(f"[wo STAD] Final ({args.runs} runs)")
    print(f"Macro AP  : {100*np.mean(all_ap):.2f} ± {100*np.std(all_ap):.2f}")
    print(f"Macro AUC : {100*np.mean(all_auc):.2f} ± {100*np.std(all_auc):.2f}")
    print(f"Micro AP  : {100*np.mean(all_miap):.2f} ± {100*np.std(all_miap):.2f}")
    print(f"Micro AUC : {100*np.mean(all_miauc):.2f} ± {100*np.std(all_miauc):.2f}")
