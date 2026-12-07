import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class STADEncoder(nn.Module):
    """Semantic-space reaction-diffusion encoder"""
    def __init__(self, in_channels, out_channels, num_steps, r=16, K=3.0,
                 alpha_init=0.8, beta_init=0.0,
                 num_wells=5, tau=0.1, well_range=1.5,
                 dropout=0.5, edge_chunk_size=0, r_chunk_size=0):
        super().__init__()
        self.num_steps = num_steps
        self.r = r
        self.K = K
        self.tau = tau
        self.num_wells = num_wells
        self.edge_chunk_size = edge_chunk_size
        self.r_chunk_size = r_chunk_size

        self.input_proj = nn.Linear(in_channels, out_channels)

        with torch.no_grad():
            Q_init = torch.randn(out_channels, r)
            Q_ortho, _ = torch.linalg.qr(Q_init)
            self.Q = nn.Parameter(Q_ortho)

        self.alpha = nn.Parameter(torch.full((num_steps,), alpha_init))
        self.beta = nn.Parameter(torch.full((num_steps,), beta_init))

        init_wells = torch.linspace(-well_range, well_range, num_wells)
        init_wells = init_wells.unsqueeze(0).repeat(r, 1)
        self.well_centers = nn.Parameter(init_wells + 0.01 * torch.randn(r, num_wells))

        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    def _diffuse_z(self, Z, edge_index):
        """PM anisotropic diffusion"""
        with torch.cuda.amp.autocast(enabled=False):
            row, col = edge_index
            E = row.size(0)
            N, r_dim = Z.shape

            work_dtype = Z.dtype

            deg = torch.bincount(row, minlength=N).to(work_dtype)
            deg_inv_sqrt = (deg + 1e-8).pow(-0.5)
            deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
            scalar_norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

            if self.edge_chunk_size > 0:
                chunk = max(100_000, self.edge_chunk_size * 16 // max(r_dim, 1))
            else:
                chunk = E

            PZ = torch.zeros(N, r_dim, device=Z.device, dtype=work_dtype)
            K_val = torch.tensor(self.K, device=Z.device, dtype=work_dtype)

            for e_start in range(0, E, chunk):
                e_end = min(e_start + chunk, E)
                r_c = row[e_start:e_end]
                c_c = col[e_start:e_end]
                chunk_E = r_c.size(0)

                diff = Z[r_c] - Z[c_c]
                lambda_ij = 1.0 / (1.0 + (diff / K_val).pow(2))
                norm = scalar_norm[e_start:e_end].unsqueeze(-1) * lambda_ij
                messages = Z[c_c] * norm

                sort_key = (r_c.float() + torch.arange(chunk_E, device=r_c.device, dtype=torch.float32) / float(chunk_E + 1))
                _, sort_idx = torch.sort(sort_key)
                PZ.index_add_(0, r_c[sort_idx], messages[sort_idx])

        return PZ

    def _multi_well_reaction(self, Z):
        """Per-channel multiwell reaction force."""
        centers = self.well_centers.unsqueeze(0) # [1, r, M]
        Z_expand = Z.unsqueeze(-1) # [N, r, 1]
        dist_sq = (Z_expand - centers).pow(2) # [N, r, M]
        weights = F.softmax(-dist_sq / (2.0 * self.tau + 1e-8), dim=-1)
        force = centers - Z_expand # [N, r, M]
        return (weights * force).sum(dim=-1) # [N, r]

    def well_diversity_loss(self, delta_min=0.3):
        wells = self.well_centers
        _, M = wells.shape
        if M < 2:
            return torch.tensor(0.0, device=self.Q.device)
        w_exp = wells.unsqueeze(-1)
        diffs = (w_exp - w_exp.transpose(-2, -1)).abs()
        mask = torch.triu(torch.ones(M, M, device=wells.device), diagonal=1).bool()
        return F.relu(delta_min - diffs[:, mask]).mean()

    @staticmethod
    def _stable_qr(Q_raw):
        Q_cpu = Q_raw.float().cpu()
        Q_ortho, R = torch.linalg.qr(Q_cpu)
        sign = torch.sign(torch.diag(R))
        sign[sign == 0] = 1.0
        return (Q_ortho * sign.unsqueeze(0)).to(Q_raw.device).to(Q_raw.dtype)

    def _step_forward(self, Z, edge_index, t):
        PZ = self._diffuse_z(Z, edge_index)
        RZ = self._multi_well_reaction(Z)
        alpha_t = self.alpha[t].to(Z.dtype)
        beta_t = self.beta[t].to(Z.dtype)
        Z_new = Z - alpha_t * (Z - PZ) - beta_t * RZ
        Z_new = torch.tanh(Z_new)
        return Z_new

    def forward(self, x, edge_index):
        H_0 = self.input_proj(x)
        Q_stable = self._stable_qr(self.Q)
        Z = H_0.float() @ Q_stable

        for t in range(self.num_steps):
            Z = checkpoint(self._step_forward, Z, edge_index,
                           torch.tensor(t, device=Z.device),
                           use_reentrant=False)

        H_feat = (Z @ Q_stable.T).to(H_0.dtype)
        H_feat = self.norm(H_feat)
        H_feat = self.dropout(H_feat)
        return H_feat

    @torch.no_grad()
    def orthogonalize_Q(self):
        self.Q.data = self._stable_qr(self.Q.data)


class WeightMLP(nn.Module):
    """per-label attention masks"""
    def __init__(self, emb_dim, num_classes, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = emb_dim
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes * emb_dim),
            nn.Sigmoid(),
        )

    def forward(self, H_feat, mask=None):
        if mask is not None:
            src = H_feat[mask]
        else:
            src = H_feat
        pooled = torch.cat([src.mean(dim=0, keepdim=True),
                            src.max(dim=0, keepdim=True).values], dim=-1)
        return self.mlp(pooled).view(self.num_classes, self.emb_dim)


class PerLabelClassifier(nn.Module):
    def __init__(self, num_classes, emb_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = emb_dim // 2
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.emb_dim = emb_dim
        self.W1 = nn.Parameter(torch.empty(num_classes, hidden_dim, emb_dim))
        self.b1 = nn.Parameter(torch.empty(num_classes, 1, hidden_dim))
        self.W2 = nn.Parameter(torch.empty(num_classes, 1, hidden_dim))
        self.b2 = nn.Parameter(torch.empty(num_classes, 1, 1))
        self.reset_parameters()

    def reset_parameters(self):
        for w in [self.W1, self.W2]:
            nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        fan = self.W1.size(-1)
        bound = 1 / (fan ** 0.5)
        nn.init.uniform_(self.b1, -bound, bound)
        nn.init.uniform_(self.b2, -0.1, 0.1)

    def forward(self, x):
        x_t = x.transpose(0, 1)
        h = torch.bmm(x_t, self.W1.transpose(1, 2)) + self.b1
        h = F.relu(h)
        out = torch.bmm(h, self.W2.transpose(1, 2)) + self.b2
        return out.squeeze(-1).transpose(0, 1)


class RandomWalk(nn.Module):
    """Skip-Gram random-walk embedding"""
    def __init__(self, num_nodes, emb_dim, walk_length, context_size,
                 walks_per_node, seed=42):
        super().__init__()
        self.num_nodes = num_nodes
        self.emb_dim = emb_dim
        self.walk_length = walk_length
        self.context_size = context_size
        self.walks_per_node = walks_per_node
        self.seed = seed
        self.embedding = nn.Embedding(num_nodes, emb_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

    @torch.no_grad()
    def generate_walks(self, graph, device=None):
        if hasattr(graph, "edge_index"):
            edge_index = graph.edge_index
        else:
            edge_index = graph
        if device is None:
            device = edge_index.device
        edge_index = edge_index.to(device)
        row, col = edge_index[0], edge_index[1]
        deg = torch.bincount(row, minlength=self.num_nodes)
        ptr = torch.zeros(self.num_nodes + 1, dtype=torch.long, device=device)
        ptr[1:] = torch.cumsum(deg, dim=0)
        start_nodes = torch.arange(self.num_nodes, device=device).repeat(self.walks_per_node)
        rng = torch.Generator(device=device)
        rng.manual_seed(self.seed)
        perm = torch.randperm(start_nodes.size(0), generator=rng, device=device)
        start_nodes = start_nodes[perm]
        n_walks = start_nodes.size(0)
        walks = torch.zeros((n_walks, self.walk_length + 1), dtype=torch.long, device=device)
        walks[:, 0] = start_nodes
        current = start_nodes
        for _ in range(self.walk_length):
            rand_val = torch.rand(n_walks, generator=rng, device=device)
            node_degree = deg[current]
            safe_deg = node_degree.clamp(min=1)
            offset = (rand_val * safe_deg).long()
            neigh_pos = ptr[current] + offset
            next_node = torch.where(node_degree > 0, col[neigh_pos], current)
            walks[:, _ + 1] = next_node
            current = next_node
        return walks

    def build_pairs_gpu(self, walks_tensor, device, max_pairs=None):
        half = self.context_size // 2
        n_walk, walk_len = walks_tensor.shape

        # ---- total number of valid (center, context) positions ----
        valid_lengths = [walk_len - abs(off) for off in range(-half, half + 1) if off != 0]
        total_pairs = n_walk * sum(valid_lengths)

        if max_pairs is not None:
            max_pairs = int(min(max_pairs, total_pairs))
        else:
            max_pairs = total_pairs

        rng = torch.Generator(device=device)
        rng.manual_seed(self.seed)

        if max_pairs >= total_pairs:
            pair_idx = torch.arange(total_pairs, device=device)
        else:
            pair_idx = torch.randint(0, total_pairs, (max_pairs,), generator=rng, dtype=torch.int64, device=device)

        pairs_per_walk = sum(valid_lengths)
        walk_idx = pair_idx // pairs_per_walk
        local_idx = pair_idx % pairs_per_walk

        cumsum = 0
        offset_tensor = torch.empty(max_pairs, dtype=torch.long, device=device)
        pos_tensor    = torch.empty(max_pairs, dtype=torch.long, device=device)

        for off in range(-half, half + 1):
            if off == 0:
                continue
            seg_len = walk_len - abs(off)
            end = cumsum + seg_len
            mask = (local_idx >= cumsum) & (local_idx < end)
            offset_tensor[mask] = off
            pos_tensor[mask]    = local_idx[mask] - cumsum
            cumsum = end

        centers  = walks_tensor[walk_idx, pos_tensor]
        contexts = walks_tensor[walk_idx, pos_tensor + offset_tensor]

        return centers, contexts


def _generate_uniform_walks(edge_index, num_nodes, walk_length, walks_per_node, seed):
    device = edge_index.device
    row, col = edge_index[0], edge_index[1]
    deg = torch.bincount(row, minlength=num_nodes)
    ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    ptr[1:] = torch.cumsum(deg, dim=0)
    start_nodes = torch.arange(num_nodes, device=device).repeat(walks_per_node)
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    perm = torch.randperm(start_nodes.size(0), generator=rng, device=device)
    start_nodes = start_nodes[perm]
    n_walks = start_nodes.size(0)
    walks = torch.zeros((n_walks, walk_length + 1), dtype=torch.long, device=device)
    walks[:, 0] = start_nodes
    current = start_nodes
    for _ in range(walk_length):
        rand_val = torch.rand(n_walks, generator=rng, device=device)
        node_degree = deg[current]
        safe_deg = node_degree.clamp(min=1)
        offset = (rand_val * safe_deg).long()
        neigh_pos = ptr[current] + offset
        next_node = torch.where(node_degree > 0, col[neigh_pos], current)
        walks[:, _ + 1] = next_node
        current = next_node
    return walks


def _generate_uniform_walks_subset(edge_index, num_nodes, walk_length, walks_per_node, seed, node_subset):
    device = edge_index.device
    row, col = edge_index[0], edge_index[1]
    deg = torch.bincount(row, minlength=num_nodes)
    ptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    ptr[1:] = torch.cumsum(deg, dim=0)
    subset = node_subset.to(device)
    start_nodes = subset.repeat(walks_per_node)
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    perm = torch.randperm(start_nodes.size(0), generator=rng, device=device)
    start_nodes = start_nodes[perm]
    n_walks = start_nodes.size(0)
    walks = torch.zeros((n_walks, walk_length + 1), dtype=torch.long, device=device)
    walks[:, 0] = start_nodes
    current = start_nodes
    for _ in range(walk_length):
        rand_val = torch.rand(n_walks, generator=rng, device=device)
        node_degree = deg[current]
        safe_deg = node_degree.clamp(min=1)
        offset = (rand_val * safe_deg).long()
        neigh_pos = ptr[current] + offset
        next_node = torch.where(node_degree > 0, col[neigh_pos], current)
        walks[:, _ + 1] = next_node
        current = next_node
    return walks


class TopoDiffusionKernel:
    def __init__(self, gamma=0.5):
        self.gamma = gamma

    def build_from_walks(self, walks, num_nodes):
        device = walks.device
        n_walks, Lp1 = walks.shape
        L = Lp1 - 1
        v0 = walks[:, 0]
        vt = walks[:, 1:]
        t_range = torch.arange(1, L + 1, device=device, dtype=torch.float32)
        decay = self.gamma ** (t_range - 1)
        rows = v0.unsqueeze(1).expand(-1, L).reshape(-1)
        cols = vt.reshape(-1)
        vals = decay.unsqueeze(0).expand(n_walks, -1).reshape(-1)
        K_sparse = torch.sparse_coo_tensor(
            torch.stack([rows, cols]), vals, (num_nodes, num_nodes)).coalesce()
        row_sum = torch.sparse.sum(K_sparse, dim=1).to_dense().clamp(min=1e-10)
        indices = K_sparse.indices()
        values = K_sparse.values()
        return torch.sparse_coo_tensor(
            indices, values / row_sum[indices[0]], (num_nodes, num_nodes)).coalesce()

    @staticmethod
    def diffuse(K_norm, E, rho=1.0):
        R_diff = torch.sparse.mm(K_norm, E)
        if rho < 1.0:
            return (1.0 - rho) * E + rho * R_diff
        return R_diff

    @staticmethod
    def diffuse_direct(edge_index, E, num_nodes, walk_length, walks_per_node,
                       gamma, alpha, seed):
        walks = _generate_uniform_walks(edge_index, num_nodes, walk_length, walks_per_node, seed)
        device = E.device
        n_walks, Lp1 = walks.shape
        L = Lp1 - 1
        v0 = walks[:, 0]
        vt = walks[:, 1:]
        t_range = torch.arange(1, L + 1, device=device, dtype=torch.float32)
        decay = gamma ** (t_range - 1)
        R_acc = torch.zeros_like(E)
        for l in range(L):
            R_acc.index_add_(0, v0, decay[l] * E[vt[:, l]])
        row_sum = torch.zeros(num_nodes, device=device)
        row_sum.index_add_(0, v0, decay.sum().expand(n_walks))
        row_sum = row_sum.clamp(min=1e-10)
        R_diff = R_acc / row_sum.unsqueeze(-1)
        if alpha < 1.0:
            return (1.0 - alpha) * E + alpha * R_diff
        return R_diff


def diffuse_chunked(edge_index, E, num_nodes, walk_length, walks_per_node, gamma, alpha, seed, node_chunk_size=50000):
    device = E.device
    D = E.size(1)
    R_out = torch.zeros(num_nodes, D, device=device)
    for start in range(0, num_nodes, node_chunk_size):
        end = min(start + node_chunk_size, num_nodes)
        subset = torch.arange(start, end, device=device)
        walks = _generate_uniform_walks_subset(
            edge_index, num_nodes, walk_length, walks_per_node, seed, subset)
        n_walks, Lp1 = walks.shape
        L = Lp1 - 1
        v0 = walks[:, 0]
        vt = walks[:, 1:]
        t_range = torch.arange(1, L + 1, device=device, dtype=torch.float32)
        decay = gamma ** (t_range - 1)
        for l in range(L):
            R_out.index_add_(0, v0, decay[l] * E[vt[:, l]])
    row_sum = torch.zeros(num_nodes, device=device)
    for start in range(0, num_nodes, node_chunk_size):
        end = min(start + node_chunk_size, num_nodes)
        subset = torch.arange(start, end, device=device)
        walks = _generate_uniform_walks_subset(
            edge_index, num_nodes, walk_length, walks_per_node, seed, subset)
        n_walks, _ = walks.shape
        v0 = walks[:, 0]
        n_per_node = walks_per_node * (gamma ** torch.arange(walk_length, device=device)).sum()
        row_sum.index_add_(0, v0, torch.full((n_walks,), n_per_node.item(), device=device))
    row_sum = row_sum.clamp(min=1e-10)
    R_out = R_out / row_sum.unsqueeze(-1)
    if alpha < 1.0:
        return (1.0 - alpha) * E + alpha * R_out
    return R_out


class IterativeTopoDiffusion(nn.Module):
    def __init__(self, num_layers, num_nodes, emb_dim, walk_length, walks_per_node, gamma, seed, rho=0.3, node_chunk_size=0):
        super().__init__()
        self.num_layers = num_layers
        self.num_nodes = num_nodes
        self.walk_length = walk_length
        self.walks_per_node = walks_per_node
        self.gamma = gamma
        self.seed = seed
        self.rho = rho
        self.node_chunk_size = node_chunk_size
        self.kernel_builder = TopoDiffusionKernel(gamma=gamma)

    def forward(self, E, edge_index):
        R = E
        for layer in range(self.num_layers):
            layer_seed = self.seed + layer * 10000 + 42
            if self.node_chunk_size > 0:
                R_diff = diffuse_chunked(
                    edge_index, R, self.num_nodes, self.walk_length,
                    self.walks_per_node, self.gamma, alpha=1.0,
                    seed=layer_seed, node_chunk_size=self.node_chunk_size)
            else:
                R_diff = TopoDiffusionKernel.diffuse_direct(
                    edge_index, R, self.num_nodes, self.walk_length,
                    self.walks_per_node, self.gamma, alpha=1.0,
                    seed=layer_seed)
            R = (1.0 - self.rho) * R + self.rho * R_diff
        return R


class FeatureTopoGCN(nn.Module):
    """Dual-channel model."""
    def __init__(self, in_channels, num_classes, D,
                 edge_index, R_topo_init, num_steps=5, r=16, K=3.0,
                 alpha_init=0.8, beta_init=0.0,
                 num_wells=5, tau=0.1, well_range=1.5,
                 freeze_topo=True, dropout=0.5,
                 edge_chunk_size=0, label_chunk_size=0, r_chunk_size=0):
        super().__init__()
        self.num_classes = num_classes
        self.D = D
        self.label_chunk_size = label_chunk_size

        self.node_encoder = STADEncoder(
            in_channels, D, num_steps,
            r=r, K=K, alpha_init=alpha_init, beta_init=beta_init,
            num_wells=num_wells, tau=tau, well_range=well_range,
            dropout=dropout, edge_chunk_size=edge_chunk_size,
            r_chunk_size=r_chunk_size)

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

    def _label_chunk_forward(self, H_feat, W):
        N_val, D = H_feat.shape
        max_bytes = 400 * 1024 * 1024
        bytes_per_node = self.label_chunk_size * D * 2
        node_chunk_size = max(1, min(N_val, max_bytes // max(1, bytes_per_node)))
        all_logits = []
        for k_start in range(0, self.num_classes, self.label_chunk_size):
            k_end = min(k_start + self.label_chunk_size, self.num_classes)
            W_c = W[k_start:k_end]
            W1_c = self.classifier.W1[k_start:k_end]
            b1_c = self.classifier.b1[k_start:k_end]
            W2_c = self.classifier.W2[k_start:k_end]
            b2_c = self.classifier.b2[k_start:k_end]
            node_logits = []
            for n_start in range(0, N_val, node_chunk_size):
                n_end = min(n_start + node_chunk_size, N_val)
                ne = H_feat[n_start:n_end]
                x_c = ne.unsqueeze(1) * W_c.unsqueeze(0)
                x_t = x_c.transpose(0, 1)
                h = torch.bmm(x_t, W1_c.transpose(1, 2)) + b1_c
                h = F.relu(h)
                out = torch.bmm(h, W2_c.transpose(1, 2)) + b2_c
                node_logits.append(out.squeeze(-1).transpose(0, 1))
            all_logits.append(torch.cat(node_logits, dim=0))
        return torch.cat(all_logits, dim=-1)

    def forward(self, x, edge_index=None, train_mask=None):
        if edge_index is None:
            edge_index = self.node_edge_index
        H_feat = self.node_encoder(x, edge_index)
        W = self.weight_mlp(H_feat, mask=train_mask)
        self.weight = W

        if self.label_chunk_size > 0:
            torch.cuda.empty_cache()
            if self.training:
                y_hat_feat = checkpoint(self._label_chunk_forward, H_feat, W,
                                        use_reentrant=False)
            else:
                y_hat_feat = self._label_chunk_forward(H_feat, W)
        else:
            disentangled = H_feat.unsqueeze(1) * W.unsqueeze(0)
            y_hat_feat = self.classifier(disentangled)

        y_hat_topo = self.shared_classifier(self.R_topo)
        eta = self.logit_mix(H_feat)
        logits = (1.0 - eta) * y_hat_feat + eta * y_hat_topo
        return logits

    def loss_sparse(self, weight):
        return weight.abs().mean()
