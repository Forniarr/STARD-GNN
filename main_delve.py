import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import random
import argparse
from torch_geometric.data import Data

from sklearn.metrics import average_precision_score, roc_auc_score
import utils
from model_delve import FeatureTopoGCN, RandomWalk, IterativeTopoDiffusion, diffuse_chunked

def get_args():
    parser = argparse.ArgumentParser(description='STAD+RWD (large-graph)')
    parser.add_argument('--data',            type=str,   default='delve', help='dataset name')
    parser.add_argument('--epochs',          type=int,   default=300,      help='training epochs')
    parser.add_argument('--lr',              type=float, default=0.02,     help='learning rate')
    parser.add_argument('--weight_decay',    type=float, default=1e-4,     help='weight decay')
    parser.add_argument('--dropout',         type=float, default=0.5,      help='dropout rate')
    parser.add_argument('--runs',            type=int,   default=3,        help='number of runs')
    parser.add_argument('--D',               type=int,   default=128,      help='embedding dimension D')
    parser.add_argument('--sparse',          type=float, default=0.001,    help='sparsity regularisation')
    parser.add_argument('--seed',            type=int,   default=7,        help='global random seed')

    # random walk
    parser.add_argument('--rw-cache-dir',    type=str,   default='./data/rw_cache', help='RW cache')
    parser.add_argument('--walk-length',     type=int,   default=50,        help='walk length')
    parser.add_argument('--context-size',    type=int,   default=5,         help='context window')
    parser.add_argument('--walks-per-node',  type=int,   default=50,        help='walks per node')
    parser.add_argument('--num-neg',         type=int,   default=5,         help='negative samples')
    parser.add_argument('--rw-epoch',        type=int,   default=20,        help='RW training epochs')
    parser.add_argument('--rw-lr',           type=float, default=0.001,     help='RW learning rate')
    parser.add_argument('--rw-batch-size',   type=int,   default=4096,      help='RW batch size')
    parser.add_argument('--rw-max-pairs',    type=int,   default=20000000,  help='RW pairs cap (0=all)')

    # STAD encoder
    parser.add_argument('--num-steps',       type=int,   default=5,         help='RD steps T')
    parser.add_argument('--r',               type=int,   default=32,        help='semantic rank r')
    parser.add_argument('--r-chunk-size',    type=int,   default=0,         help='r sub-chunk size (0=auto: min(r,16))')
    parser.add_argument('--K',               type=float, default=2.0,       help='PM gradient threshold K')
    parser.add_argument('--alpha',           type=float, default=0.8,       help='alpha init')
    parser.add_argument('--beta',            type=float, default=0.0,       help='beta init')
    parser.add_argument('--num-wells',       type=int,   default=5,         help='well count M')
    parser.add_argument('--tau',             type=float, default=0.1,       help='well temperature tau')
    parser.add_argument('--well-range',      type=float, default=1.5,       help='well init range')
    parser.add_argument('--amp',             type=int,   default=1,         help='AMP (1=on)')

    # memory optimisation
    parser.add_argument('--edge-chunk-size', type=int,   default=1000000,  help='edge chunk size (0=off)')
    parser.add_argument('--label-chunk-size',type=int,   default=50,        help='label chunk size (0=off)')

    # topology diffusion
    parser.add_argument('--num-diff-layers', type=int,   default=6,         help='topo diff layers L')
    parser.add_argument('--gamma',           type=float, default=0.5,       help='walk decay gamma')
    parser.add_argument('--rho',             type=float, default=0.3,       help='topo diff step rho')
    parser.add_argument('--topo-chunk-size', type=int,   default=50000,    help='node chunk size for topo diff (0=direct, >0=chunked)')

    return parser.parse_args()


def set_global_seed(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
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
        logits = model(data.x, data.edge_index)
        y_train = data.y[train_mask.cpu()].to(device)
        pos_sample = y_train.sum(dim=0)
        weight = (y_train.shape[0] - pos_sample) / (pos_sample + 1)
        weight = torch.clamp(weight, min=1, max=5).to(device)
        main_loss = F.binary_cross_entropy_with_logits(
            logits[train_mask], y_train, pos_weight=weight)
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
    torch.cuda.empty_cache()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask, args):
    model.eval()
    with torch.cuda.amp.autocast(enabled=bool(args.amp)):
        logits = model(data.x, data.edge_index)
    probs = torch.sigmoid(logits[mask]).cpu().numpy()
    labels = data.y[mask.cpu()].numpy()
    ap_list, auc_list = [], []
    for i in range(labels.shape[1]):
        y_true = labels[:, i]
        if len(np.unique(y_true)) < 2:
            continue
        ap_list.append(average_precision_score(y_true, probs[:, i]))
        auc_list.append(roc_auc_score(y_true, probs[:, i]))
    torch.cuda.empty_cache()
    macro_ap  = np.mean(ap_list) if ap_list else 0.0
    macro_auc = np.mean(auc_list) if auc_list else 0.0
    micro_ap  = average_precision_score(labels.flatten(), probs.flatten())
    micro_auc = roc_auc_score(labels.flatten(), probs.flatten())
    return macro_ap, macro_auc, micro_ap, micro_auc


@torch.no_grad()
def evaluate_both(model, data, val_mask, test_mask, args):
    model.eval()
    with torch.cuda.amp.autocast(enabled=bool(args.amp)):
        logits = model(data.x, data.edge_index)
    def _compute(mask):
        probs = torch.sigmoid(logits[mask]).cpu().numpy()
        labels = data.y[mask.cpu()].numpy()
        ap_list, auc_list = [], []
        for i in range(labels.shape[1]):
            y_true = labels[:, i]
            if len(np.unique(y_true)) < 2:
                continue
            ap_list.append(average_precision_score(y_true, probs[:, i]))
            auc_list.append(roc_auc_score(y_true, probs[:, i]))
        macro_ap  = np.mean(ap_list) if ap_list else 0.0
        macro_auc = np.mean(auc_list) if auc_list else 0.0
        micro_ap  = average_precision_score(labels.flatten(), probs.flatten())
        micro_auc = roc_auc_score(labels.flatten(), probs.flatten())
        return macro_ap, macro_auc, micro_ap, micro_auc
    result = (*_compute(val_mask), *_compute(test_mask))
    torch.cuda.empty_cache()
    return result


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


args = get_args()
set_global_seed(args.seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

g = utils.load_data(args.data)
data = Data(x=g['feat'].float(), y=g['label'].float(),
            edge_index=g['edge_index'])
data.x = data.x.to(device).half()
data.edge_index = data.edge_index.to(device)
N = data.x.size(0)
K = data.y.size(1)
d_in = data.x.size(1)

print("=" * 50)
print(f"Dataset : {args.data}")
print(f"  Nodes: {N}  Edges: {data.edge_index.size(1)}  "
      f"Features: {d_in}  Labels: {K}")

R_0 = get_or_train_rw_emb(
    graph=data, N=N, D=args.D, device=device, dataset=args.data,
    walk_length=args.walk_length, context_size=args.context_size,
    walks_per_node=args.walks_per_node, num_neg=args.num_neg,
    epochs=args.rw_epoch, lr=args.rw_lr, batch_size=args.rw_batch_size,
    seed=args.seed, cache_dir=args.rw_cache_dir,
    max_pairs=args.rw_max_pairs)

print("=" * 50)
print(f"Topo diffusion: L={args.num_diff_layers}  gamma={args.gamma}  "
      f"rho={args.rho}")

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
        node_chunk_size=args.topo_chunk_size,
    ).to(device)
    R_topo = diffuser(R_0_gpu, data.edge_index).cpu()
    torch.save(R_topo, topo_cache)
    print(f"  Topo diffusion done; cached: {topo_cache}")

print(f"  R_topo shape: {list(R_topo.shape)}")
R_topo = R_topo.half()
print("=" * 50)

all_ap, all_auc, all_miap, all_miauc = [], [], [], []

for run in range(args.runs):
    print("=" * 50)
    print(f"Run {run+1}/{args.runs}")
    print("=" * 50)
    train_mask, val_mask, test_mask = utils.load_mask(
        args.data, runs=run, num_nodes=N)
    train_mask = train_mask.to(device)
    val_mask   = val_mask.to(device)
    test_mask  = test_mask.to(device)

    set_global_seed(args.seed + run)
    model = FeatureTopoGCN(
        in_channels=d_in, num_classes=K, D=args.D,
        edge_index=data.edge_index, R_topo_init=R_topo,
        num_steps=args.num_steps, r=args.r, K=args.K,
        alpha_init=args.alpha, beta_init=args.beta,
        num_wells=args.num_wells, tau=args.tau,
        well_range=args.well_range,
        dropout=args.dropout,
        edge_chunk_size=args.edge_chunk_size,
        label_chunk_size=args.label_chunk_size,
        r_chunk_size=args.r_chunk_size,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp)) \
        if device.type == 'cuda' else None

    save_path = f'./data/checkpoints/delve_{args.data}_run{run}_best.pt'
    os.makedirs('./data/checkpoints', exist_ok=True)
    stopper = utils.EarlyStopper(
        num_trials=2,
        save_path=save_path,
        save_graph_path=save_path.replace('.pt', '_graph.pt'),
        batch_idx_path=save_path.replace('.pt', '_batch.pt'),
    )

    for epoch in range(1, args.epochs + 1):
        loss = train(model, data, optimizer, args, train_mask, scaler)

        if epoch % 20 == 0 or epoch == 1:
            val_ap, val_auc, val_miap, val_miauc, \
                test_ap, test_auc, test_miap, test_miauc = \
                evaluate_both(model, data, val_mask, test_mask, args)
            print(f'  Epoch {epoch:03d} | Loss: {loss:.4f} '
                  f'| Val AP: {val_ap:.4f} | Val AUC: {val_auc:.4f}'
                  f'| Test AP: {test_ap:.4f} | Test AUC: {test_auc:.4f}'
                  f'| Test mAP: {test_miap:.4f} | Test mAUC: {test_miauc:.4f}')
            if not stopper.is_continuable(model, None, None,
                                          val_ap, val_miap,
                                          val_auc, val_miauc):
                print(f"  Early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, map_location=device))
    test_ap, test_auc, test_miap, test_miauc = evaluate(
        model, data, test_mask, args)
    print(f'  => Test AP: {test_ap:.4f} | Test AUC: {test_auc:.4f} '
          f'| Test mAP: {test_miap:.4f} | Test mAUC: {test_miauc:.4f}')

    all_ap.append(test_ap)
    all_auc.append(test_auc)
    all_miap.append(test_miap)
    all_miauc.append(test_miauc)

print("=" * 50)
print("Final")
print(f"Macro AP  : {100*np.mean(all_ap):.2f} ± {100*np.std(all_ap):.2f}")
print(f"Macro AUC : {100*np.mean(all_auc):.2f} ± {100*np.std(all_auc):.2f}")
print(f"Micro AP  : {100*np.mean(all_miap):.2f} ± {100*np.std(all_miap):.2f}")
print(f"Micro AUC : {100*np.mean(all_miauc):.2f} ± {100*np.std(all_miauc):.2f}")

os.makedirs('log', exist_ok=True)
cfg = os.path.join('log', f'{args.data}.config')
with open(cfg, 'w', encoding='utf-8') as f:
    for k, v in sorted(vars(args).items()):
        f.write(f'{k}: {v}\n')
print(f'[CONFIG] saved: {cfg}')
