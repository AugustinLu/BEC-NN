import torch
import torch.nn as nn
import numpy as np
import os
import sys

def parse_nnp_file(filepath):
    """
    Parses a legacy .nnp parameter file and returns a dictionary
    of its key-value pairs and arrays.
    """
    params = {}
    with open(filepath, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].split('#')[0].strip()
        if not line:
            i += 1
            continue

        parts = line.split()
        key = parts[0]

        # Simple scalar properties
        if key in ['nelements', 'nlayer_a', 'nlayer_b',
                   'node_h1_a', 'node_h2_a', 'node_h3_a', 'node_h4_a', 'node_out_a',
                   'node_h1_b', 'node_h2_b', 'node_h3_b', 'node_h4_b', 'node_out_b']:
            params[key] = int(parts[1])
            i += 1
            continue

        # Global cutoff
        if key == 'cutoff_distance':
            params[key] = float(parts[1])
            i += 1
            continue

        # Array parsing helpers
        if key.startswith('num_g_') or key.startswith('num_g2_') or key.startswith('num_g5_'):
            params[key] = int(parts[1])
            i += 1
            continue

        if key.startswith('param_g2') or key.startswith('param_g5') or \
           key.startswith('g2_') or key.startswith('g5_') or \
           key.startswith('weight_a') or key.startswith('weight_b'):

            # Read scalar definitions for weights
            if key in ['weight_a_params', 'weight_b_params']:
                params[key] = int(parts[1])
                i += 1
                continue

            # Collect array lines until next non-indented keyword
            arr_data = []
            i += 1
            while i < len(lines):
                sub_line = lines[i].split('#')[0].strip()
                if not sub_line:
                    i += 1
                    continue
                # Check if this line actually starts a new block
                tokens = sub_line.split()
                first_token = tokens[0]

                # Check if it looks like a number
                is_number = True
                try:
                    float(first_token)
                except ValueError:
                    is_number = False

                if not is_number:
                    break

                if key.startswith('param_g2'):
                    arr_data.append([float(tokens[0]), float(tokens[1])]) # eta, rs
                elif key.startswith('param_g5'):
                    arr_data.append([float(tokens[0]), float(tokens[1]), float(tokens[2]), float(tokens[3])]) # eta, theta, zeta, lambda
                elif key.startswith('g2_') or key.startswith('g5_'):
                    arr_data.append([int(tokens[0]), float(tokens[1])]) # index, val
                elif key.startswith('weight_'):
                    arr_data.append([int(tokens[0]), float(tokens[1])]) # index, val
                i += 1

            params[key] = arr_data
            continue

        # Catch all others (like element names)
        if key == 'elements':
            params[key] = parts[1:]
            i += 1
            continue

        i += 1

    return params

def extract_model_params(params, elem_type):
    """
    Extracts the structured PyTorch parameters for a given element type (e.g. 'a' or 'b').
    """
    prefix = elem_type

    # Symm function counts
    g2_a = params.get(f'num_g2_{prefix}_a', 0)
    g2_b = params.get(f'num_g2_{prefix}_b', 0)
    g5_aa = params.get(f'num_g5_{prefix}_aa', 0)
    g5_ab = params.get(f'num_g5_{prefix}_ab', 0)
    g5_bb = params.get(f'num_g5_{prefix}_bb', 0)

    # MLP structure
    nlayer = params[f'nlayer_{prefix}']
    nodes = []
    # input node size is the sum of all symmetry functions
    input_size = g2_a + g2_b + g5_aa + g5_ab + g5_bb
    nodes.append(input_size)
    for i in range(1, nlayer - 1):
        nodes.append(params[f'node_h{i}_{prefix}'])
    nodes.append(params[f'node_out_{prefix}'])

    # Reconstruct weights
    weight_flat = [x[1] for x in params[f'weight_{prefix}']]
    idx = 0
    weights = []
    biases = []

    for i in range(nlayer - 1):
        n_in = nodes[i]
        n_out = nodes[i+1]

        # weights are usually stored in Fortran order or row-major. Let's assume standard row-major (out, in)
        # But looking at C++ code:
        # for (int j = 0; j < layer[i]; j++) { // inputs
        #   for (int k = 0; k < layer[i+1]; k++) { // outputs
        #      w[i][j][k] = weight[count]; count++;
        #   }
        # }
        # This implies shape is (in, out) in flat array.
        w_size = n_in * n_out
        w = np.array(weight_flat[idx:idx+w_size]).reshape(n_in, n_out).T # Transpose to (out, in) for PyTorch Linear
        idx += w_size
        weights.append(torch.tensor(w, dtype=torch.float32))

        b_size = n_out
        b = np.array(weight_flat[idx:idx+b_size])
        idx += b_size
        biases.append(torch.tensor(b, dtype=torch.float32))

    return {
        'nodes': nodes,
        'weights': weights,
        'biases': biases,
        'g2_a': params.get(f'param_g2_{prefix}_a', []),
        'g2_b': params.get(f'param_g2_{prefix}_b', []),
        'g5_aa': params.get(f'param_g5_{prefix}_aa', []),
        'g5_ab': params.get(f'param_g5_{prefix}_ab', []),
        'g5_bb': params.get(f'param_g5_{prefix}_bb', []),
        'g2_a_max': [x[1] for x in params.get(f'g2_{prefix}_a_max', [])],
        'g2_a_min': [x[1] for x in params.get(f'g2_{prefix}_a_min', [])],
        'g2_b_max': [x[1] for x in params.get(f'g2_{prefix}_b_max', [])],
        'g2_b_min': [x[1] for x in params.get(f'g2_{prefix}_b_min', [])],
        'g5_aa_max': [x[1] for x in params.get(f'g5_{prefix}_aa_max', [])],
        'g5_aa_min': [x[1] for x in params.get(f'g5_{prefix}_aa_min', [])],
        'g5_ab_max': [x[1] for x in params.get(f'g5_{prefix}_ab_max', [])],
        'g5_ab_min': [x[1] for x in params.get(f'g5_{prefix}_ab_min', [])],
        'g5_bb_max': [x[1] for x in params.get(f'g5_{prefix}_bb_max', [])],
        'g5_bb_min': [x[1] for x in params.get(f'g5_{prefix}_bb_min', [])],
    }


class ElementMLP(nn.Module):
    def __init__(self, params):
        super().__init__()
        layers = []
        n_layers = len(params['weights'])
        for i in range(n_layers):
            lin = nn.Linear(params['nodes'][i], params['nodes'][i+1])
            lin.weight.data = params['weights'][i]
            lin.bias.data = params['biases'][i]
            layers.append(lin)
            if i < n_layers - 1:
                layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)

        # We need to explicitly scale inputs using min/max values
        mins = []
        maxs = []
        mins.extend(params['g2_a_min'])
        mins.extend(params['g2_b_min'])
        mins.extend(params['g5_aa_min'])
        mins.extend(params['g5_ab_min'])
        mins.extend(params['g5_bb_min'])

        maxs.extend(params['g2_a_max'])
        maxs.extend(params['g2_b_max'])
        maxs.extend(params['g5_aa_max'])
        maxs.extend(params['g5_ab_max'])
        maxs.extend(params['g5_bb_max'])

        self.register_buffer('mins', torch.tensor(mins, dtype=torch.float32))
        self.register_buffer('maxs', torch.tensor(maxs, dtype=torch.float32))

        # We also need to correct the g5 values before scaling (the C++ code multiplies g5 by 2^(1-zeta))
        # We will embed this logic into the model.
        # However, looking at the code, it multiplies g5_a_aa by `pow(2.0, 1.0 - zeta)`. We should do this dynamically or statically.
        # Since zeta is fixed per symmetry function, we can precalculate the multipliers.
        g5_mults = []
        # g2 has no multiplier
        g5_mults.extend([1.0] * (len(params['g2_a_min']) + len(params['g2_b_min'])))
        for g5 in params['g5_aa']: g5_mults.append(2.0 ** (1.0 - g5[2])) # g5[2] is zeta
        for g5 in params['g5_ab']: g5_mults.append(2.0 ** (1.0 - g5[2]))
        for g5 in params['g5_bb']: g5_mults.append(2.0 ** (1.0 - g5[2]))

        self.register_buffer('g5_mults', torch.tensor(g5_mults, dtype=torch.float32))

    def forward(self, x):
        # x shape: (N, num_symm_funcs)
        x = x * self.g5_mults
        x_scaled = (2.0 * (x - self.mins)) / (self.maxs - self.mins) - 1.0
        return self.mlp(x_scaled)


class NNPModel(nn.Module):
    def __init__(self, params_a, params_b, is_bec=False):
        super().__init__()
        self.is_bec = is_bec
        self.mlp_a = ElementMLP(params_a)
        self.mlp_b = ElementMLP(params_b)

    def forward(self, x_a, x_b):
        # x_a: Symm functions for element A
        # x_b: Symm functions for element B
        out_a = self.mlp_a(x_a)
        out_b = self.mlp_b(x_b)
        return out_a, out_b


if __name__ == '__main__':
    # Build models and export

    # 1. Force NNP
    params = parse_nnp_file('models/lammps_force.nnp')
    params_a = extract_model_params(params, 'a')
    params_b = extract_model_params(params, 'b')
    model = NNPModel(params_a, params_b, is_bec=False)

    scripted_model = torch.jit.script(model)
    scripted_model.save('models/nnp_torch.pt')
    print("Saved models/nnp_torch.pt")

    # 2. BEC NNP
    params_bec = parse_nnp_file('models/lammps_born.nnp')
    params_bec_a = extract_model_params(params_bec, 'a')
    params_bec_b = extract_model_params(params_bec, 'b')
    model_bec = NNPModel(params_bec_a, params_bec_b, is_bec=True)

    scripted_model_bec = torch.jit.script(model_bec)
    scripted_model_bec.save('models/bec_torch.pt')
    print("Saved models/bec_torch.pt")
