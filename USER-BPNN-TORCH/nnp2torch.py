import torch
import torch.nn as nn
import numpy as np
import sys
import math

def parse_nnp_file(filepath):
    data = {}
    with open(filepath, 'r') as f:
        lines = f.readlines()

    current_key = None
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue

        parts = line.split()

        # Check if it's a key declaration without value
        if len(parts) == 1 and not parts[0].replace('-', '').replace('.', '').isdigit():
            current_key = parts[0]
            data[current_key] = []
        elif len(parts) == 2 and not parts[0].replace('-', '').replace('.', '').isdigit() and parts[0] not in ['weight_a', 'weight_b', 'bias_a', 'bias_b', 'weight_a_params', 'weight_b_params', 'bias_a_params', 'bias_b_params']:
            data[parts[0]] = float(parts[1]) if '.' in parts[1] else int(parts[1])
        elif len(parts) == 2 and parts[0] in ['weight_a_params', 'weight_b_params', 'bias_a_params', 'bias_b_params']:
            data[parts[0]] = int(parts[1])
        else:
            if current_key:
                if len(parts) == 2 and parts[0].isdigit():
                    data[current_key].append(float(parts[1]))
                else:
                    data[current_key].append([float(p) for p in parts])

    return data

class ElementNetwork(nn.Module):
    def __init__(self, n_in, n_h1, n_h2, n_out, weights):
        super(ElementNetwork, self).__init__()

        self.fc1 = nn.Linear(n_in, n_h1, dtype=torch.float64)
        self.fc2 = nn.Linear(n_h1, n_h2, dtype=torch.float64)
        self.fc3 = nn.Linear(n_h2, n_out, dtype=torch.float64)

        w_idx = 0
        w1_all = np.array(weights[w_idx : w_idx + n_h1 * (n_in + 1)])
        w1_all = w1_all.reshape(n_h1, n_in + 1)
        b1 = torch.tensor(w1_all[:, 0], dtype=torch.float64)
        w1 = torch.tensor(w1_all[:, 1:], dtype=torch.float64)
        w_idx += n_h1 * (n_in + 1)

        w2_all = np.array(weights[w_idx : w_idx + n_h2 * (n_h1 + 1)])
        w2_all = w2_all.reshape(n_h2, n_h1 + 1)
        b2 = torch.tensor(w2_all[:, 0], dtype=torch.float64)
        w2 = torch.tensor(w2_all[:, 1:], dtype=torch.float64)
        w_idx += n_h2 * (n_h1 + 1)

        w3_all = np.array(weights[w_idx : w_idx + n_out * (n_h2 + 1)])
        w3_all = w3_all.reshape(n_out, n_h2 + 1)
        b3 = torch.tensor(w3_all[:, 0], dtype=torch.float64)
        w3 = torch.tensor(w3_all[:, 1:], dtype=torch.float64)

        self.fc1.weight.data = w1
        self.fc1.bias.data = b1
        self.fc2.weight.data = w2
        self.fc2.bias.data = b2
        self.fc3.weight.data = w3
        self.fc3.bias.data = b3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = torch.tanh(x)
        x = self.fc2(x)
        x = torch.tanh(x)
        x = self.fc3(x)
        return x

class FastBPNN(nn.Module):
    def __init__(self, data):
        super(FastBPNN, self).__init__()
        self.cutoff = float(data['cutoff_distance'])
        self.register_buffer('cutoff_sq', torch.tensor(self.cutoff**2, dtype=torch.float64))

        self.eforce_z = float(data.get('eforce_z', 1.0))
        self.register_buffer('eforce_z_tensor', torch.tensor(self.eforce_z, dtype=torch.float64))

        # Output offsets for G features
        self.n_g2_aa = data['num_g2_a_a']
        self.n_g2_ab = data['num_g2_a_b']
        self.n_g5_aa = data['num_g5_a_aa']
        self.n_g5_ab = data['num_g5_a_ab']
        self.n_g5_bb = data['num_g5_a_bb']

        self.n_g2_ba = data['num_g2_b_a']
        self.n_g2_bb = data['num_g2_b_b']
        self.n_g5_baa = data['num_g5_b_aa']
        self.n_g5_bab = data['num_g5_b_ab']
        self.n_g5_bbb = data['num_g5_b_bb']

        # A network
        self.net_a = ElementNetwork(
            self.n_g2_aa + self.n_g2_ab + self.n_g5_aa + self.n_g5_ab + self.n_g5_bb,
            data['node_h1_a'], data['node_h2_a'], data['node_out_a'], data['weight_a']
        )
        # B network
        self.net_b = ElementNetwork(
            self.n_g2_ba + self.n_g2_bb + self.n_g5_baa + self.n_g5_bab + self.n_g5_bbb,
            data['node_h1_b'], data['node_h2_b'], data['node_out_b'], data['weight_b']
        )

        # Min/max bounds for A
        a_min = data.get('g2_a_a_min', []) + data.get('g2_a_b_min', []) + data.get('g5_a_aa_min', []) + data.get('g5_a_ab_min', []) + data.get('g5_a_bb_min', [])
        a_max = data.get('g2_a_a_max', []) + data.get('g2_a_b_max', []) + data.get('g5_a_aa_max', []) + data.get('g5_a_ab_max', []) + data.get('g5_a_bb_max', [])
        self.register_buffer('a_min', torch.tensor(a_min, dtype=torch.float64))
        self.register_buffer('a_max', torch.tensor(a_max, dtype=torch.float64))

        # Min/max bounds for B
        b_min = data.get('g2_b_a_min', []) + data.get('g2_b_b_min', []) + data.get('g5_b_aa_min', []) + data.get('g5_b_ab_min', []) + data.get('g5_b_bb_min', [])
        b_max = data.get('g2_b_a_max', []) + data.get('g2_b_b_max', []) + data.get('g5_b_aa_max', []) + data.get('g5_b_ab_max', []) + data.get('g5_b_bb_max', [])
        self.register_buffer('b_min', torch.tensor(b_min, dtype=torch.float64))
        self.register_buffer('b_max', torch.tensor(b_max, dtype=torch.float64))

        # --- Type A parameters ---
        def get_g2(prefix):
            params = data.get(f'param_{prefix}', [])
            return torch.tensor([p[0] for p in params], dtype=torch.float64), torch.tensor([p[1] for p in params], dtype=torch.float64)

        eta2_a_a, rs2_a_a = get_g2('g2_a_a')
        eta2_a_b, rs2_a_b = get_g2('g2_a_b')
        self.register_buffer('eta2_a_a', eta2_a_a)
        self.register_buffer('rs2_a_a', rs2_a_a)
        self.register_buffer('eta2_a_b', eta2_a_b)
        self.register_buffer('rs2_a_b', rs2_a_b)

        def get_g5(prefix):
            params = data.get(f'param_{prefix}', [])
            return (torch.tensor([p[0] for p in params], dtype=torch.float64),
                    torch.tensor([p[1] for p in params], dtype=torch.float64),
                    torch.tensor([p[2] for p in params], dtype=torch.float64),
                    torch.tensor([p[3] for p in params], dtype=torch.float64))

        eta5_a_aa, theta5_a_aa, zeta5_a_aa, R_s_a_aa = get_g5('g5_a_aa')
        eta5_a_ab, theta5_a_ab, zeta5_a_ab, R_s_a_ab = get_g5('g5_a_ab')
        eta5_a_bb, theta5_a_bb, zeta5_a_bb, R_s_a_bb = get_g5('g5_a_bb')

        self.register_buffer('eta5_a_aa', eta5_a_aa)
        self.register_buffer('theta5_a_aa', theta5_a_aa)
        self.register_buffer('zeta5_a_aa', zeta5_a_aa)
        self.register_buffer('R_s_a_aa', R_s_a_aa)
        self.register_buffer('c_a_aa', torch.pow(2.0, 1.0 - zeta5_a_aa))

        self.register_buffer('eta5_a_ab', eta5_a_ab)
        self.register_buffer('theta5_a_ab', theta5_a_ab)
        self.register_buffer('zeta5_a_ab', zeta5_a_ab)
        self.register_buffer('R_s_a_ab', R_s_a_ab)
        self.register_buffer('c_a_ab', torch.pow(2.0, 1.0 - zeta5_a_ab))

        self.register_buffer('eta5_a_bb', eta5_a_bb)
        self.register_buffer('theta5_a_bb', theta5_a_bb)
        self.register_buffer('zeta5_a_bb', zeta5_a_bb)
        self.register_buffer('R_s_a_bb', R_s_a_bb)
        self.register_buffer('c_a_bb', torch.pow(2.0, 1.0 - zeta5_a_bb))

        # --- Type B parameters ---
        eta2_b_a, rs2_b_a = get_g2('g2_b_a')
        eta2_b_b, rs2_b_b = get_g2('g2_b_b')
        self.register_buffer('eta2_b_a', eta2_b_a)
        self.register_buffer('rs2_b_a', rs2_b_a)
        self.register_buffer('eta2_b_b', eta2_b_b)
        self.register_buffer('rs2_b_b', rs2_b_b)

        eta5_b_aa, theta5_b_aa, zeta5_b_aa, R_s_b_aa = get_g5('g5_b_aa')
        eta5_b_ab, theta5_b_ab, zeta5_b_ab, R_s_b_ab = get_g5('g5_b_ab')
        eta5_b_bb, theta5_b_bb, zeta5_b_bb, R_s_b_bb = get_g5('g5_b_bb')

        self.register_buffer('eta5_b_aa', eta5_b_aa)
        self.register_buffer('theta5_b_aa', theta5_b_aa)
        self.register_buffer('zeta5_b_aa', zeta5_b_aa)
        self.register_buffer('R_s_b_aa', R_s_b_aa)
        self.register_buffer('c_b_aa', torch.pow(2.0, 1.0 - zeta5_b_aa))

        self.register_buffer('eta5_b_ab', eta5_b_ab)
        self.register_buffer('theta5_b_ab', theta5_b_ab)
        self.register_buffer('zeta5_b_ab', zeta5_b_ab)
        self.register_buffer('R_s_b_ab', R_s_b_ab)
        self.register_buffer('c_b_ab', torch.pow(2.0, 1.0 - zeta5_b_ab))

        self.register_buffer('eta5_b_bb', eta5_b_bb)
        self.register_buffer('theta5_b_bb', theta5_b_bb)
        self.register_buffer('zeta5_b_bb', zeta5_b_bb)
        self.register_buffer('R_s_b_bb', R_s_b_bb)
        self.register_buffer('c_b_bb', torch.pow(2.0, 1.0 - zeta5_b_bb))

    def _fc(self, r: torch.Tensor) -> torch.Tensor:
        mask = r < self.cutoff
        fc = torch.zeros_like(r)
        fc[mask] = 0.5 * (torch.cos(math.pi * r[mask] / self.cutoff) + 1.0)
        return fc

    def calc_g2(self, r_ij: torch.Tensor, fc_ij: torch.Tensor, eta: torch.Tensor, rs: torch.Tensor) -> torch.Tensor:
        eta_v = eta.unsqueeze(0)
        rs_v = rs.unsqueeze(0)
        return torch.exp(-eta_v * (r_ij.unsqueeze(1) - rs_v)**2) * fc_ij.unsqueeze(1)

    def calc_g5(self, rij_val: torch.Tensor, rik_val: torch.Tensor, theta_val: torch.Tensor, fc_ij_ik: torch.Tensor,
                eta: torch.Tensor, theta_param: torch.Tensor, zeta: torch.Tensor, rs: torch.Tensor, c_pre: torch.Tensor) -> torch.Tensor:
        eta_v = eta.unsqueeze(0)
        theta_p_v = theta_param.unsqueeze(0)
        zeta_v = zeta.unsqueeze(0)
        rs_v = rs.unsqueeze(0)
        c_pre_v = c_pre.unsqueeze(0)

        rij_rik_half = (rij_val.unsqueeze(1) + rik_val.unsqueeze(1)) * 0.5
        exp_ij_ik = torch.exp(-eta_v * (rij_rik_half - rs_v)**2)

        g5_const_0 = 1.0 + theta_p_v * theta_val.unsqueeze(1)
        g5_const_1 = torch.pow(g5_const_0, zeta_v)

        return g5_const_1 * exp_ij_ik * fc_ij_ik.unsqueeze(1) * c_pre_v

    def forward(self, coords: torch.Tensor, types: torch.Tensor, edge_index: torch.Tensor, nlocal: int) -> torch.Tensor:
        # coords: (N, 3)
        # types: (N) - integer 0 or 1
        # edge_index: (2, M) - [center, neighbor]
        # nlocal: int - number of local atoms

        N = coords.shape[0]
        i = edge_index[0]
        j = edge_index[1]

        r_v = coords[j] - coords[i]
        r = torch.norm(r_v, dim=1)

        mask = r < self.cutoff
        i = i[mask]
        j = j[mask]
        r_v = r_v[mask]
        r = r[mask]

        fc = self._fc(r)

        types_i = types[i]
        types_j = types[j]

        G_a = torch.zeros((N, self.n_g2_aa + self.n_g2_ab + self.n_g5_aa + self.n_g5_ab + self.n_g5_bb), dtype=torch.float64, device=coords.device)
        G_b = torch.zeros((N, self.n_g2_ba + self.n_g2_bb + self.n_g5_baa + self.n_g5_bab + self.n_g5_bbb), dtype=torch.float64, device=coords.device)

        # A-A
        mask_aa = (types_i == 0) & (types_j == 0)
        if mask_aa.any():
            g2_aa = self.calc_g2(r[mask_aa], fc[mask_aa], self.eta2_a_a, self.rs2_a_a)
            G_a[:, :self.n_g2_aa].index_add_(0, i[mask_aa], g2_aa)

        # A-B
        mask_ab = (types_i == 0) & (types_j == 1)
        if mask_ab.any():
            g2_ab = self.calc_g2(r[mask_ab], fc[mask_ab], self.eta2_a_b, self.rs2_a_b)
            G_a[:, self.n_g2_aa : self.n_g2_aa + self.n_g2_ab].index_add_(0, i[mask_ab], g2_ab)

        # B-A
        mask_ba = (types_i == 1) & (types_j == 0)
        if mask_ba.any():
            g2_ba = self.calc_g2(r[mask_ba], fc[mask_ba], self.eta2_b_a, self.rs2_b_a)
            G_b[:, :self.n_g2_ba].index_add_(0, i[mask_ba], g2_ba)

        # B-B
        mask_bb = (types_i == 1) & (types_j == 1)
        if mask_bb.any():
            g2_bb = self.calc_g2(r[mask_bb], fc[mask_bb], self.eta2_b_b, self.rs2_b_b)
            G_b[:, self.n_g2_ba : self.n_g2_ba + self.n_g2_bb].index_add_(0, i[mask_bb], g2_bb)

        # Vectorized G5 over all neighbors using scatter or advanced indexing
        # For TorchScript, we can use torch.unique
        # Better: create triplets i, j, k

        # Let's vectorize this safely for TorchScript

        M = i.shape[0]
        # Vectorized G5 over all neighbors using scatter or advanced indexing
        # For TorchScript, we can use torch.unique
        # Better: create triplets i, j, k

        # We can construct edge indices by broadcasting.
        # But for N nodes and max D degree, we can just do a loop or use an adjacency index.
        # Here we avoid loop by grouping via sparse or indexing if possible, but TorchScript
        # limits us to loops or scatter. A fully vectorized `torch.where` can be memory intensive O(M^2).

        # To avoid the slow loop in TorchScript, we can do a sparse trick:
        # 1. find degree of each node
        _, counts = torch.unique_consecutive(i, return_counts=True)
        # However, i is not necessarily sorted.
        i_sorted, sorted_idx = torch.sort(i)
        unique_i, counts = torch.unique_consecutive(i_sorted, return_counts=True)

        if M > 0:
            j_sorted = j[sorted_idx]
            r_sorted = r[sorted_idx]
            r_v_sorted = r_v[sorted_idx]
            fc_sorted = fc[sorted_idx]
            types_j_sorted = types[j_sorted]

            # To vectorize: we create an array of "start" indices for each group
            starts = torch.cat([torch.tensor([0], device=i.device), torch.cumsum(counts, dim=0)[:-1]])

            # Create a block diagonal-like index structure to get all pairs (j, k) within the same i.
            # Number of pairs per group: count * count
            num_pairs = counts * counts
            total_pairs = num_pairs.sum().item()

            # Construct indices
            # For a group of size C, we want relative indices 0..C-1 x 0..C-1
            # We can use repeat and tile.
            if total_pairs > 0:
                # We can generate the indices
                # Using TorchScript-compatible operations

                # A simple loop over groups is still needed to construct the flat indices if we don't have a C++ extension,
                # but we can do it with torch operations:
                # Let's just keep the loop but make it just collect indices to do ONE big vectorized calculation.

                all_u_i = []
                all_j_idx = []
                all_k_idx = []

                offset = 0
                for idx in range(unique_i.shape[0]):
                    u_i = unique_i[idx]
                    count = counts[idx]
                    if count >= 2:
                        # create 1D arrays of size count * count - count
                        arange = torch.arange(count, device=i.device)
                        j_grid_idx = arange.view(-1, 1).expand(count, count)
                        k_grid_idx = arange.view(1, -1).expand(count, count)

                        valid_mask = j_grid_idx != k_grid_idx
                        j_idx = j_grid_idx[valid_mask] + offset
                        k_idx = k_grid_idx[valid_mask] + offset

                        all_u_i.append(u_i.expand(j_idx.shape[0]))
                        all_j_idx.append(j_idx)
                        all_k_idx.append(k_idx)

                    offset += count

                if len(all_u_i) > 0:
                    flat_u_i = torch.cat(all_u_i)
                    flat_j_idx = torch.cat(all_j_idx)
                    flat_k_idx = torch.cat(all_k_idx)

                    rij_val = r_sorted[flat_j_idx]
                    rik_val = r_sorted[flat_k_idx]
                    rij_v_val = r_v_sorted[flat_j_idx]
                    rik_v_val = r_v_sorted[flat_k_idx]
                    fc_ij_val = fc_sorted[flat_j_idx]
                    fc_ik_val = fc_sorted[flat_k_idx]

                    type_j_val = types_j_sorted[flat_j_idx]
                    type_k_val = types_j_sorted[flat_k_idx]
                    type_u_i_val = types[flat_u_i]

                    dot = torch.sum(rij_v_val * rik_v_val, dim=1)
                    theta_val = dot / (rij_val * rik_val)
                    fc_ij_ik = fc_ij_val * fc_ik_val

                    # Compute G5 for A
                    mask_a = (type_u_i_val == 0)
                    if mask_a.any():
                        flat_u_i_a = flat_u_i[mask_a]
                        type_j_a = type_j_val[mask_a]
                        type_k_a = type_k_val[mask_a]

                        rij_a = rij_val[mask_a]
                        rik_a = rik_val[mask_a]
                        theta_a = theta_val[mask_a]
                        fc_a = fc_ij_ik[mask_a]

                        # A-AA
                        mask2 = (type_j_a == 0) & (type_k_a == 0)
                        if mask2.any():
                            val = self.calc_g5(rij_a[mask2], rik_a[mask2], theta_a[mask2], fc_a[mask2],
                                               self.eta5_a_aa, self.theta5_a_aa, self.zeta5_a_aa, self.R_s_a_aa, self.c_a_aa)
                            G_a[:, self.n_g2_aa + self.n_g2_ab : self.n_g2_aa + self.n_g2_ab + self.n_g5_aa].index_add_(0, flat_u_i_a[mask2], val)

                        # A-AB
                        mask2 = (type_j_a == 0) & (type_k_a == 1)
                        if mask2.any():
                            val = self.calc_g5(rij_a[mask2], rik_a[mask2], theta_a[mask2], fc_a[mask2],
                                               self.eta5_a_ab, self.theta5_a_ab, self.zeta5_a_ab, self.R_s_a_ab, self.c_a_ab)
                            offset_ab = self.n_g2_aa + self.n_g2_ab + self.n_g5_aa
                            G_a[:, offset_ab : offset_ab + self.n_g5_ab].index_add_(0, flat_u_i_a[mask2], val)

                        # A-BB
                        mask2 = (type_j_a == 1) & (type_k_a == 1)
                        if mask2.any():
                            val = self.calc_g5(rij_a[mask2], rik_a[mask2], theta_a[mask2], fc_a[mask2],
                                               self.eta5_a_bb, self.theta5_a_bb, self.zeta5_a_bb, self.R_s_a_bb, self.c_a_bb)
                            offset_bb = self.n_g2_aa + self.n_g2_ab + self.n_g5_aa + self.n_g5_ab
                            G_a[:, offset_bb : offset_bb + self.n_g5_bb].index_add_(0, flat_u_i_a[mask2], val)

                    # Compute G5 for B
                    mask_b = (type_u_i_val == 1)
                    if mask_b.any():
                        flat_u_i_b = flat_u_i[mask_b]
                        type_j_b = type_j_val[mask_b]
                        type_k_b = type_k_val[mask_b]

                        rij_b = rij_val[mask_b]
                        rik_b = rik_val[mask_b]
                        theta_b = theta_val[mask_b]
                        fc_b = fc_ij_ik[mask_b]

                        # B-AA
                        mask2 = (type_j_b == 0) & (type_k_b == 0)
                        if mask2.any():
                            val = self.calc_g5(rij_b[mask2], rik_b[mask2], theta_b[mask2], fc_b[mask2],
                                               self.eta5_b_aa, self.theta5_b_aa, self.zeta5_b_aa, self.R_s_b_aa, self.c_b_aa)
                            G_b[:, self.n_g2_ba + self.n_g2_bb : self.n_g2_ba + self.n_g2_bb + self.n_g5_baa].index_add_(0, flat_u_i_b[mask2], val)

                        # B-AB
                        mask2 = (type_j_b == 0) & (type_k_b == 1)
                        if mask2.any():
                            val = self.calc_g5(rij_b[mask2], rik_b[mask2], theta_b[mask2], fc_b[mask2],
                                               self.eta5_b_ab, self.theta5_b_ab, self.zeta5_b_ab, self.R_s_b_ab, self.c_b_ab)
                            offset_ab = self.n_g2_ba + self.n_g2_bb + self.n_g5_baa
                            G_b[:, offset_ab : offset_ab + self.n_g5_bab].index_add_(0, flat_u_i_b[mask2], val)

                        # B-BB
                        mask2 = (type_j_b == 1) & (type_k_b == 1)
                        if mask2.any():
                            val = self.calc_g5(rij_b[mask2], rik_b[mask2], theta_b[mask2], fc_b[mask2],
                                               self.eta5_b_bb, self.theta5_b_bb, self.zeta5_b_bb, self.R_s_b_bb, self.c_b_bb)
                            offset_bb = self.n_g2_ba + self.n_g2_bb + self.n_g5_baa + self.n_g5_bab
                            G_b[:, offset_bb : offset_bb + self.n_g5_bbb].index_add_(0, flat_u_i_b[mask2], val)

        # Normalize
        G_a = (2.0 * (G_a - self.a_min) / (self.a_max - self.a_min)) - 1.0
        G_b = (2.0 * (G_b - self.b_min) / (self.b_max - self.b_min)) - 1.0

        # Predict Energy
        E = torch.zeros(N, dtype=torch.float64, device=coords.device)

        mask_a = (types == 0)
        mask_b = (types == 1)

        if mask_a.any():
            E[mask_a] = self.net_a(G_a[mask_a]).squeeze(-1)
        if mask_b.any():
            E[mask_b] = self.net_b(G_b[mask_b]).squeeze(-1)

        # Optional: In LAMMPS we pass nlocal in?
        # If we just sum over E, we need to be careful with ghost atoms!
        # In this Python script, we'll assume the caller passes only atoms whose energy should be summed,
        # OR the caller (C++) computes forces via coords.grad, which will correctly distribute forces to ghosts
        # as long as we sum ALL energies (local + ghost) that depend on ghost coords?
        # NO! If we sum ghost atom energies, their forces will be double counted!
        # A LAMMPS ML potential pair style typically needs to sum energy ONLY for local atoms:
        # We can pass `nlocal` as an argument.

        # We sum ONLY the energy of local atoms and scale by eforce_z if present
        # eforce_z scales the gradients natively.
        return torch.sum(E[:nlocal]) * self.eforce_z_tensor

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python nnp2torch.py <model.nnp> <output.pt>")
        sys.exit(1)

    data = parse_nnp_file(sys.argv[1])
    model = FastBPNN(data)

    scripted_model = torch.jit.script(model)
    scripted_model.save(sys.argv[2])
    print(f"Model saved to {sys.argv[2]}")
