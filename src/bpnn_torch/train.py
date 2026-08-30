import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import ase.io
import argparse
import os
import re
import numpy as np

from bpnn_torch.model import BPNNModel, BPNNEnergyForce, BPNNBorn

def parse_yaml_params(config):
    g2_params = {}
    g5_params = {}

    if 'g2_parameters' in config:
        for pair_key, params_list in config['g2_parameters'].items():
            etas, rss = [], []
            for p in params_list:
                etas.append(p['eta'])
                rss.append(p.get('rs', 0.0))
            g2_params[pair_key] = {
                'eta': torch.tensor(etas, dtype=torch.float32),
                'rs': torch.tensor(rss, dtype=torch.float32)
            }

    if 'g5_parameters' in config:
        for triplet_key, params_list in config['g5_parameters'].items():
            etas, zetas, lams = [], [], []
            for p in params_list:
                etas.append(p['eta'])
                zetas.append(p['zeta'])
                lams.append(p['lambda'])
            g5_params[triplet_key] = {
                'eta': torch.tensor(etas, dtype=torch.float32),
                'zeta': torch.tensor(zetas, dtype=torch.float32),
                'lambda_': torch.tensor(lams, dtype=torch.float32)
            }

    return g2_params, g5_params

def construct_edge_index(coords, rc):
    # O(N^2) for simplicity, can be optimized for large systems
    # For PyTorch, broadcasting
    dist_mat = torch.cdist(coords, coords)
    edge_index = torch.nonzero((dist_mat <= rc) & (dist_mat > 0.0), as_tuple=False).t()
    return edge_index

def train_model(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    data_path = config['data']['train']
    rc = config['model']['rc']
    elements = config['model']['elements']
    hidden_layers = config['model'].get('hidden_layers', [20, 20])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    g2_params, g5_params = parse_yaml_params(config['model'])

    # Initialize energy/force model
    base_model_ef = BPNNModel(elements, rc, g2_params, g5_params, hidden_layers=hidden_layers, output_dim=1)
    model_ef = BPNNEnergyForce(base_model_ef).to(device)

    # Initialize BEC model
    base_model_bec = BPNNModel(elements, rc, g2_params, g5_params, hidden_layers=hidden_layers, output_dim=9)
    model_bec = BPNNBorn(base_model_bec).to(device)

    optimizer_ef = optim.Adam(model_ef.parameters(), lr=1e-3)
    optimizer_bec = optim.Adam(model_bec.parameters(), lr=1e-3)

    print(f"Loading data from {data_path}...")
    atoms_list = ase.io.read(data_path, index=':')
    print(f"Loaded {len(atoms_list)} structures.")

    element_to_idx = {el: i for i, el in enumerate(elements)}

    # Single short epoch for demonstration
    for atoms in atoms_list:
        coords = torch.tensor(atoms.positions, dtype=torch.float32, device=device, requires_grad=True)

        species_idx = [element_to_idx.get(sym, -1) for sym in atoms.get_chemical_symbols()]
        species = torch.tensor(species_idx, dtype=torch.long, device=device)

        edge_index = construct_edge_index(coords, rc).to(device)

        # 1. Train Energy/Force
        if 'energy' in atoms.info and 'forces' in atoms.arrays:
            target_energy = torch.tensor(atoms.info['energy'], dtype=torch.float32, device=device)
            target_forces = torch.tensor(atoms.arrays['forces'], dtype=torch.float32, device=device)

            optimizer_ef.zero_grad()
            pred_energy, pred_forces = model_ef(coords, species, edge_index)

            loss_ef = nn.MSELoss()(pred_energy, target_energy) + 0.1 * nn.MSELoss()(pred_forces, target_forces)
            loss_ef.backward()
            optimizer_ef.step()

        # 2. Train BEC
        if 'born_effective_charges' in atoms.arrays:
            target_bec = torch.tensor(atoms.arrays['born_effective_charges'], dtype=torch.float32, device=device)

            optimizer_bec.zero_grad()
            pred_bec = model_bec(coords, species, edge_index)

            loss_bec = nn.MSELoss()(pred_bec, target_bec)
            loss_bec.backward()
            optimizer_bec.step()

    print("Mock Training Complete.")

    # Exporting models
    scripted_ef = torch.jit.script(model_ef)
    scripted_ef.save("lammps_force.pt")

    scripted_bec = torch.jit.script(model_bec)
    scripted_bec.save("lammps_born.pt")

    print("Models exported to lammps_force.pt and lammps_born.pt.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="input.yaml")
    args = parser.parse_args()

    train_model(args.config)

def create_ase_calculator(model_path, device='cpu'):
    """
    Example stub for creating an ASE calculator from the trained PyTorch model.
    """
    from ase.calculators.calculator import Calculator, all_changes
    class BPNNCalculator(Calculator):
        implemented_properties = ['energy', 'forces', 'born_effective_charges']
        def __init__(self, model, **kwargs):
            super().__init__(**kwargs)
            self.model = model
            self.device = device

        def calculate(self, atoms=None, properties=['energy', 'forces'], system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            # Evaluate model.pt here to get energy and forces natively through ASE
            pass

    return BPNNCalculator
