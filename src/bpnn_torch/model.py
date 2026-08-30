import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from .symmetry_functions import SymmetryFunctions

class BPNNModel(nn.Module):
    def __init__(self, elements: List[str], rc: float,
                 g2_params: Dict[str, Dict[str, torch.Tensor]],
                 g5_params: Dict[str, Dict[str, torch.Tensor]],
                 hidden_layers: List[int], output_dim: int = 1):
        super().__init__()
        self.elements = elements
        self.rc = rc
        self.output_dim = output_dim

        self.sym_funcs = SymmetryFunctions(elements, rc, g2_params, g5_params)

        # We need an nn.ModuleList for TorchScript compilation instead of ModuleDict to iterate easily
        self.mlps = nn.ModuleList()
        self.desc_dims = []
        for elem in elements:
            input_dim = self.sym_funcs.desc_lengths.get(elem, 0)
            self.desc_dims.append(input_dim)
            if input_dim == 0:
                self.mlps.append(nn.Sequential())
                continue

            layers = []
            prev_dim = input_dim
            for h_dim in hidden_layers:
                layers.append(nn.Linear(prev_dim, h_dim))
                layers.append(nn.Tanh())
                prev_dim = h_dim
            layers.append(nn.Linear(prev_dim, output_dim))

            self.mlps.append(nn.Sequential(*layers))

    def forward(self, coords: torch.Tensor, species: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:

        N = coords.shape[0]
        descriptors = self.sym_funcs(coords, species, edge_index)

        outputs = torch.zeros((N, self.output_dim), dtype=coords.dtype, device=coords.device)

        idx = 0
        for mlp in self.mlps:
            input_dim = self.desc_dims[idx]
            if input_dim > 0:
                mask = (species == idx)
                if mask.any():
                    desc_masked = descriptors[mask][:, :input_dim]
                    outputs[mask] = mlp(desc_masked)
            idx += 1

        return outputs

class BPNNEnergyForce(nn.Module):
    def __init__(self, base_model: BPNNModel):
        super().__init__()
        self.model = base_model

    def forward(self, coords: torch.Tensor, species: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        atomic_energies = self.model(coords, species, edge_index)
        total_energy = atomic_energies.sum()

        grad_outputs = torch.ones_like(total_energy)
        grads = torch.autograd.grad(
            outputs=[total_energy],
            inputs=[coords],
            grad_outputs=torch.jit.annotate(Optional[List[Optional[torch.Tensor]]], [grad_outputs]),
            create_graph=True,
            retain_graph=True
        )[0]
        if grads is not None:
            forces = -grads
        else:
            forces = torch.zeros_like(coords)

        return total_energy, forces

class BPNNBorn(nn.Module):
    def __init__(self, base_model: BPNNModel):
        super().__init__()
        self.model = base_model

    def forward(self, coords: torch.Tensor, species: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        bec_tensors = self.model(coords, species, edge_index)
        mean_bec = bec_tensors.mean(dim=0, keepdim=True)
        bec_tensors_asr = bec_tensors - mean_bec
        return bec_tensors_asr
