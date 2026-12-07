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

import utils
from model_ppi import STADEncoder, WeightMLP, PerLabelClassifier


class FeatureOnlyGCN(nn.Module):
    """STAD encoder + per-label classifier, NO topology branch."""
    def __init__(self, in_channels, num_classes, D,
                 edge_index, num_steps=3, r=64, K=2.0,
                 alpha_init=0.8, beta_init=0.0,
                 num_wells=4, tau=0.25, well_range=1.0,
                 dropout=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.D = D

        self.node_encoder = STADEncoder(
            in_channels, D, num_steps,
            r=r, K=K, alpha_init=alpha_init, beta_init=beta_init,
            num_wells=num_wells, tau=tau, well_range=well_range,
            dropout=dropout)

        self.weight_mlp = WeightMLP(D, num_classes)
        self.classifier = PerLabelClassifier(num_classes, D)
        self.register_buffer('node_edge_index', edge_index)

    def forward(self, x, edge_index=None, train_mask=None):
        if edge_index is None:
            edge_index = self.node_edge_index
        H_feat = self.node_encoder(x, edge_index)
        W = self.weight_mlp(H_feat, mask=train_mask)
        self.weight = W
        disentangled = H_feat.unsqueeze(1) * W.unsqueeze(0)
        logits = self.classifier(disentangled)
        return logits

    def loss_sparse(self, weight):
        return weight.abs().mean()


def get_args():
    p = argparse.ArgumentParser(description='Ablation: w/o RWD')
    p.add_argument('--data',            type=str,   default='humloc')
    p.add_argument('--epochs',          type=int,   default=300)
    p.add_argument('--lr',              type=float, default=0.02)
    p.add_argument('--weight_decay',    type=float, default=1e-4)
    p.add_argument('--dropout',         type=float, default=0.7)
    p.add_argument('--runs',            type=int,   default=5)
    p.add_argument('--D',               type=int,   default=128)
    p.add_argument('--sparse',          type=float, default=0.001)
    p.add_argument('--seed',            type=int,   default=7)
    p.add_argument('--num-steps',       type=int,   default=3)
    p.add_argument('--r',               type=int,   default=64)
    p.add_argument('--K',               type=float, default=2.5)
    p.add_argument('--alpha',           type=float, default=0.9)
    p.add_argument('--beta',            type=float, default=0.0)
    p.add_argument('--num-wells',       type=int,   default=3)
    p.add_argument('--tau',             type=float, default=0.25)
    p.add_argument('--well-range',      type=float, default=2.0)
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
    model.node_encoder.orthogonalize_Q()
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
    print(f"[wo RWD] {args.data}: N={N}  F={d_in}  K={K}  D={args.D}")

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

        model = FeatureOnlyGCN(
            in_channels=d_in, num_classes=K, D=args.D,
            edge_index=data.edge_index,
            num_steps=args.num_steps, r=args.r, K=args.K,
            alpha_init=args.alpha, beta_init=args.beta,
            num_wells=args.num_wells, tau=args.tau,
            well_range=args.well_range, dropout=args.dropout,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                     weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp)) \
            if device.type == 'cuda' else None

        save_path = f'./checkpoints/woRWD_{args.data}_run{run}.pt'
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
    print(f"[wo RWD] Final ({args.runs} runs)")
    print(f"Macro AP  : {100*np.mean(all_ap):.2f} ± {100*np.std(all_ap):.2f}")
    print(f"Macro AUC : {100*np.mean(all_auc):.2f} ± {100*np.std(all_auc):.2f}")
    print(f"Micro AP  : {100*np.mean(all_miap):.2f} ± {100*np.std(all_miap):.2f}")
    print(f"Micro AUC : {100*np.mean(all_miauc):.2f} ± {100*np.std(all_miauc):.2f}")
