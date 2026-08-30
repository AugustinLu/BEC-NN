import torch
import torch.nn as nn
from typing import Dict, List, Tuple

class SymmetryFunctions(nn.Module):
    def __init__(self, elements: List[str], rc: float,
                 g2_params: Dict[str, Dict[str, torch.Tensor]],
                 g5_params: Dict[str, Dict[str, torch.Tensor]]):
        super().__init__()
        self.elements = elements
        self.rc = rc
        self.num_elements = len(elements)
        self.element_to_idx = {elem: i for i, elem in enumerate(elements)}

        self.desc_lengths = {}

        # To compute things efficiently, we will flatten parameters into tensors
        # aligned with pair/triplet types

        # G2 parameters: shape (num_elements, num_elements, max_num_params)
        max_g2 = 0
        for params in g2_params.values():
            max_g2 = max(max_g2, len(params['eta']))

        self.g2_eta = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, max_g2), requires_grad=False)
        self.g2_rs = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, max_g2), requires_grad=False)
        self.num_g2 = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, dtype=torch.long), requires_grad=False)

        # G5 parameters: shape (num_elements, num_elements, num_elements, max_num_params)
        max_g5 = 0
        for params in g5_params.values():
            max_g5 = max(max_g5, len(params['eta']))

        self.g5_eta = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, self.num_elements, max_g5), requires_grad=False)
        self.g5_zeta = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, self.num_elements, max_g5), requires_grad=False)
        self.g5_lambda = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, self.num_elements, max_g5), requires_grad=False)
        self.num_g5 = nn.Parameter(torch.zeros(self.num_elements, self.num_elements, self.num_elements, dtype=torch.long), requires_grad=False)

        for ce in elements:
            length = 0
            idx_c = self.element_to_idx[ce]

            for ne in elements:
                idx_n = self.element_to_idx[ne]
                pair_key = f"{ce}_{ne}"
                if pair_key in g2_params:
                    eta = g2_params[pair_key]['eta']
                    rs = g2_params[pair_key]['rs']
                    n = len(eta)
                    self.g2_eta[idx_c, idx_n, :n] = eta
                    self.g2_rs[idx_c, idx_n, :n] = rs
                    self.num_g2[idx_c, idx_n] = n
                    length += n

            for ne1 in elements:
                for ne2 in elements:
                    idx_n1 = self.element_to_idx[ne1]
                    idx_n2 = self.element_to_idx[ne2]
                    triplet_key = f"{ce}_{ne1}_{ne2}"
                    if triplet_key in g5_params:
                        eta = g5_params[triplet_key]['eta']
                        zeta = g5_params[triplet_key]['zeta']
                        lam = g5_params[triplet_key]['lambda_']
                        n = len(eta)
                        self.g5_eta[idx_c, idx_n1, idx_n2, :n] = eta
                        self.g5_zeta[idx_c, idx_n1, idx_n2, :n] = zeta
                        self.g5_lambda[idx_c, idx_n1, idx_n2, :n] = lam
                        self.num_g5[idx_c, idx_n1, idx_n2] = n
                        length += n

            self.desc_lengths[ce] = length

    def fc(self, r: torch.Tensor) -> torch.Tensor:
        mask = r <= self.rc
        return 0.5 * (torch.cos(torch.pi * r / self.rc) + 1.0) * mask

    def forward(self, coords: torch.Tensor, species: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Calculates G2 and G5 symmetry functions.
        coords: (N, 3)
        species: (N,) integers representing element indices
        edge_index: (2, E) neighbor pairs
        """
        N = coords.size(0)
        i = edge_index[0]
        j = edge_index[1]

        r_ij_vec = coords[j] - coords[i]
        r_ij = torch.norm(r_ij_vec, dim=1)
        fc_ij = self.fc(r_ij)

        c_species = species[i]
        n_species = species[j]

        etas_g2 = self.g2_eta[c_species, n_species] # (E, max_g2)
        rss_g2 = self.g2_rs[c_species, n_species] # (E, max_g2)

        diff = r_ij.unsqueeze(1) - rss_g2 # (E, max_g2)
        g2_val = torch.exp(-etas_g2 * diff**2) * fc_ij.unsqueeze(1) # (E, max_g2)

        max_len = 0
        for ce in self.elements:
            if self.desc_lengths[ce] > max_len:
                max_len = self.desc_lengths[ce]
        descriptors = torch.zeros((N, max_len), dtype=coords.dtype, device=coords.device)

        for ce in self.elements:
            idx_c = self.element_to_idx[ce]
            mask_c = (species == idx_c)
            if not mask_c.any():
                continue

            offset = 0
            for ne in self.elements:
                idx_n = self.element_to_idx[ne]
                num_params = self.num_g2[idx_c, idx_n].item()
                if num_params > 0:
                    edge_mask = (c_species == idx_c) & (n_species == idx_n)
                    if edge_mask.any():
                        g2_filtered = g2_val[edge_mask, :num_params]
                        i_filtered = i[edge_mask]
                        descriptors[:, offset:offset+num_params].index_add_(0, i_filtered, g2_filtered)
                    offset += num_params

            for ne1 in self.elements:
                for ne2 in self.elements:
                    idx_n1 = self.element_to_idx[ne1]
                    idx_n2 = self.element_to_idx[ne2]
                    num_params = self.num_g5[idx_c, idx_n1, idx_n2].item()
                    if num_params == 0:
                        continue

                    edge_mask1 = (c_species == idx_c) & (n_species == idx_n1)
                    edge_mask2 = (c_species == idx_c) & (n_species == idx_n2)

                    if not (edge_mask1.any() and edge_mask2.any()):
                        offset += num_params
                        continue

                    e1_indices = edge_mask1.nonzero().squeeze(-1)
                    e2_indices = edge_mask2.nonzero().squeeze(-1)

                    i1 = i[e1_indices]
                    i2 = i[e2_indices]

                    mesh1, mesh2 = torch.meshgrid(e1_indices, e2_indices, indexing='ij')
                    valid_pairs = (i[mesh1] == i[mesh2]) & (j[mesh1] != j[mesh2])

                    valid_e1 = mesh1[valid_pairs]
                    valid_e2 = mesh2[valid_pairs]

                    if len(valid_e1) > 0:
                        r_ij_t = r_ij_vec[valid_e1]
                        r_ik_t = r_ij_vec[valid_e2]

                        dist_ij = r_ij_t.norm(2, dim=1)
                        dist_ik = r_ik_t.norm(2, dim=1)

                        fc_ij_t = self.fc(dist_ij)
                        fc_ik_t = self.fc(dist_ik)
                        fc_ijk = fc_ij_t * fc_ik_t

                        cos_theta = (r_ij_t * r_ik_t).sum(dim=1) / (dist_ij * dist_ik)
                        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)

                        eta = self.g5_eta[idx_c, idx_n1, idx_n2, :num_params]
                        zeta = self.g5_zeta[idx_c, idx_n1, idx_n2, :num_params]
                        lam = self.g5_lambda[idx_c, idx_n1, idx_n2, :num_params]

                        term1 = (1.0 + lam.unsqueeze(0) * cos_theta.unsqueeze(1))**zeta.unsqueeze(0)
                        term2 = torch.exp(-eta.unsqueeze(0) * (dist_ij.unsqueeze(1)**2 + dist_ik.unsqueeze(1)**2))
                        g5_val = (2.0**(1.0 - zeta.unsqueeze(0))) * term1 * term2 * fc_ijk.unsqueeze(1)

                        descriptors[:, offset:offset+num_params].index_add_(0, i[valid_e1], g5_val)

                    offset += num_params

        return descriptors
