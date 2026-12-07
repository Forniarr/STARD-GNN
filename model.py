import torch
import torch.nn.functional as F
import torch.nn as nn


class STADEncoder(nn.Module):
    """Semantic-space reaction-diffusion encoder."""
    def __init__(self, in_channels, out_channels, num_steps, r=16, K=3.0,
                 alpha_init=0.8, beta_init=0.0,
                 num_wells=5, tau=0.1, well_range=1.5,
                 dropout=0.5):
        super().__init__()
        self.num_steps = num_steps
        self.r = r
        self.K = K
        self.tau = tau
        self.num_wells = num_wells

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

        self.register_buffer('_cached_edge_index_hash', torch.tensor(0))
        self.register_buffer('_cached_scalar_norm', torch.empty(0))
        self.register_buffer('_cached_row', torch.empty(0, dtype=torch.long))
        self.register_buffer('_cached_col', torch.empty(0, dtype=torch.long))


    def _ensure_scalar_norm(self, edge_index):
        row, col = edge_index
        N = int(row.max().item()) + 1
        h = row.size(0) * 31 + int(row.sum().item()) + int(col.sum().item())
        if h == self._cached_edge_index_hash.item() and self._cached_scalar_norm.numel() > 0:
            return self._cached_row, self._cached_col, self._cached_scalar_norm

        deg = torch.bincount(row, minlength=N).float()
        deg_inv_sqrt = (deg + 1e-8).pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        scalar_norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        self._cached_edge_index_hash.fill_(h)
        self._cached_scalar_norm = scalar_norm
        self._cached_row = row
        self._cached_col = col
        return row, col, scalar_norm

    def _diffuse_z(self, Z, edge_index):
        """PM anisotropic diffusion"""
        with torch.cuda.amp.autocast(enabled=False):
            row, col, scalar_norm = self._ensure_scalar_norm(edge_index)
            N, r_dim = Z.shape

            edge_diff = torch.abs(Z[row] - Z[col]) # [E, r]
            lambda_ij = 1.0 / (1.0 + (edge_diff / self.K).pow(2)) # [E, r]

            norm = scalar_norm.unsqueeze(-1) * lambda_ij # [E, r]
            messages = Z[col] * norm  # [E, r]

            E = row.size(0)
            sort_key = row.float() + torch.arange(E, device=row.device,dtype=torch.float32) / float(E + 1)
            _, sort_idx = torch.sort(sort_key)
            PZ = torch.zeros(N, r_dim, device=Z.device, dtype=torch.float32)
            PZ.index_add_(0, row[sort_idx], messages[sort_idx])
        return PZ

    def _multi_well_reaction(self, Z):
        """Per-channel multiwell reaction force."""
        centers = self.well_centers.unsqueeze(0) # [1, r, M]
        Z_expand = Z.unsqueeze(-1) # [N, r, 1]
        dist_sq = (Z_expand - centers).pow(2)  # [N, r, M]
        weights = F.softmax(-dist_sq / (2.0 * self.tau + 1e-8), dim=-1)
        force = centers - Z_expand  # [N, r, M]
        return (weights * force).sum(dim=-1) # [N, r]

    def well_diversity_loss(self, delta_min=0.3):
        """Penalise well-centre pairs that are too close within the same channel."""
        wells = self.well_centers  # [r, M]
        _, M = wells.shape
        if M < 2:
            return torch.tensor(0.0, device=self.Q.device)
        w_exp = wells.unsqueeze(-1)                                   # [r, M, 1]
        diffs = (w_exp - w_exp.transpose(-2, -1)).abs()               # [r, M, M]
        mask = torch.triu(torch.ones(M, M, device=wells.device), diagonal=1).bool()
        close_penalty = F.relu(delta_min - diffs[:, mask])
        return close_penalty.mean()

    @staticmethod
    def _stable_qr(Q_raw):
        Q_cpu = Q_raw.float().cpu()
        Q_ortho, R = torch.linalg.qr(Q_cpu)
        sign = torch.sign(torch.diag(R))
        sign[sign == 0] = 1.0
        return (Q_ortho * sign.unsqueeze(0)).to(Q_raw.device).to(Q_raw.dtype)

    def forward(self, x, edge_index):
        H_0 = self.input_proj(x)  # [N, d]

        Q_stable = self._stable_qr(self.Q)
        Z = H_0.float() @ Q_stable  # [N, r]

        for t in range(self.num_steps):
            PZ = self._diffuse_z(Z, edge_index) # diffusion
            RZ = self._multi_well_reaction(Z) # reaction
            Z = Z - self.alpha[t] * (Z - PZ) - self.beta[t] * RZ
            Z = torch.tanh(Z)

        H_feat = (Z @ Q_stable.T).to(H_0.dtype)  # [N, d]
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
            src = H_feat[mask] # [M, D]
        else:
            src = H_feat
        pooled = torch.cat([src.mean(dim=0, keepdim=True),
                            src.max(dim=0, keepdim=True).values], dim=-1)
        return self.mlp(pooled).view(self.num_classes, self.emb_dim)  # [K, D]


class PerLabelClassifier(nn.Module):
    def __init__(self, num_classes, emb_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = emb_dim // 2
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(emb_dim, hidden_dim),
                          nn.ReLU(),
                          nn.Linear(hidden_dim, 1))
            for _ in range(num_classes)
        ])

    def forward(self, x):
        return torch.cat([head(x[:, k, :]) for k, head in enumerate(self.heads)], dim=-1)


class RandomWalk(nn.Module):
    """Skip-Gram random-walk embedding for topology channel."""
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

        if max_pairs is not None:
            total_possible = n_walk * (self.context_size - 1)
            max_pairs = int(min(max_pairs, total_possible))
            rng = torch.Generator(device=device)
            rng.manual_seed(self.seed)
            perm = torch.randperm(total_possible, generator=rng, device=device)[:max_pairs]
            offsets = perm // n_walk
            offsets = torch.where(offsets < half, offsets - half, offsets - half + 1)
            offset_uniq = torch.unique(offsets)
            centers_list, ctx_list = [], []
            for off in offset_uniq:
                mask = offsets == off
                n_this = mask.sum().item()
                off_int = int(off.item())
                if off_int < 0:
                    c = walks_tensor[:, -off_int:].flatten()
                    ctx = walks_tensor[:, :walk_len + off_int].flatten()
                else:
                    c = walks_tensor[:, :-off_int].flatten()
                    ctx = walks_tensor[:, off_int:].flatten()
                n_avail = c.size(0)
                idx = torch.randperm(n_avail, generator=rng, device=device)[:n_this]
                centers_list.append(c[idx])
                ctx_list.append(ctx[idx])
            centers = torch.cat(centers_list) if centers_list else walks_tensor[:0, 0]
            contexts = torch.cat(ctx_list) if ctx_list else walks_tensor[:0, 0]
            return centers, contexts

        centers_list, ctx_list = [], []
        for offset in range(-half, half + 1):
            if offset == 0:
                continue
            if offset < 0:
                c = walks_tensor[:, -offset:].flatten()
                ctx = walks_tensor[:, :walk_len + offset].flatten()
            else:
                c = walks_tensor[:, :-offset].flatten()
                ctx = walks_tensor[:, offset:].flatten()
            centers_list.append(c)
            ctx_list.append(ctx)
        centers = torch.cat(centers_list)
        contexts = torch.cat(ctx_list)
        return centers, contexts


def _generate_uniform_walks(edge_index, num_nodes, walk_length,
                            walks_per_node, seed):
    """Uniform random walks on pure topology."""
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


class TopoDiffusionKernel:
    """Build row-normalised topological diffusion kernel from walk paths."""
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
            torch.stack([rows, cols]), vals, (num_nodes, num_nodes)
        ).coalesce()

        row_sum = torch.sparse.sum(K_sparse, dim=1).to_dense().clamp(min=1e-10)
        indices = K_sparse.indices()
        values = K_sparse.values()
        return torch.sparse_coo_tensor(
            indices, values / row_sum[indices[0]], (num_nodes, num_nodes)
        ).coalesce()

    @staticmethod
    def diffuse(K_norm, E, rho=1.0):
        R_diff = torch.sparse.mm(K_norm, E)
        if rho < 1.0:
            return (1.0 - rho) * E + rho * R_diff
        return R_diff


class IterativeTopoDiffusion(nn.Module):
    """Iterative topological diffusion: R_tau = (1-rho) R_{tau-1} + rho K_tau R_{tau-1}."""
    def __init__(self, num_layers, num_nodes, emb_dim, walk_length,
                 walks_per_node, gamma, seed, rho=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.num_nodes = num_nodes
        self.walk_length = walk_length
        self.walks_per_node = walks_per_node
        self.gamma = gamma
        self.seed = seed
        self.rho = rho
        self.kernel_builder = TopoDiffusionKernel(gamma=gamma)

    def forward(self, E, edge_index):
        R = E
        for layer in range(self.num_layers):
            layer_seed = self.seed + layer * 10000 + 42
            walks = _generate_uniform_walks(
                edge_index, self.num_nodes, self.walk_length,
                self.walks_per_node, seed=layer_seed)
            K_norm = self.kernel_builder.build_from_walks(walks, self.num_nodes)
            R_diff = TopoDiffusionKernel.diffuse(K_norm, R)
            R = (1.0 - self.rho) * R + self.rho * R_diff
        return R


class FeatureTopoGCN(nn.Module):
    """Dual-channel model: feature channel (STAD) + topology channel (RWD)."""
    def __init__(self, in_channels, num_classes, D,
                 edge_index, R_topo_init, num_steps=5, r=16, K=3.0,
                 alpha_init=0.8, beta_init=0.0,
                 num_wells=5, tau=0.1, well_range=1.5,
                 freeze_topo=True, dropout=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.D = D

        self.node_encoder = STADEncoder(
            in_channels, D, num_steps,
            r=r, K=K, alpha_init=alpha_init, beta_init=beta_init,
            num_wells=num_wells, tau=tau, well_range=well_range,
            dropout=dropout)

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

        H_feat = self.node_encoder(x, edge_index) # [N, D]

        W = self.weight_mlp(H_feat, mask=train_mask) # [K, D]
        self.weight = W

        disentangled = H_feat.unsqueeze(1) * W.unsqueeze(0) # [N, K, D]
        y_hat_feat = self.classifier(disentangled) # [N, K]

        y_hat_topo = self.shared_classifier(self.R_topo) # [N, K]
        eta = self.logit_mix(H_feat)  # [N, 1]
        logits = (1.0 - eta) * y_hat_feat + eta * y_hat_topo # [N, K]

        return logits

    def loss_sparse(self, weight):
        return weight.abs().mean()
