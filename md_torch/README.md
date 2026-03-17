# PyTorch Molecular Dynamics Example

This directory contains a standalone example for running the GPU-accelerated PyTorch Behler-Parrinello Neural Network models inside LAMMPS.

## 1. Prepare the Models

Before running the simulation, you must compile the plaintext `.nnp` parameters into binary PyTorch TorchScript files (`.pt`) using the Python conversion script. This requires `torch` and `numpy`.

```bash
cd md_torch
python ../USER-BPNN-TORCH/nnp2torch.py lammps_force.nnp lammps_force.pt
python ../USER-BPNN-TORCH/nnp2torch.py lammps_born.nnp lammps_born.pt
```

## 2. Run the Simulation

Ensure your `lmp` executable has been compiled with the `USER-BPNN-TORCH` package enabled.

Execute the MD script:
```bash
/path/to/lammps/build/lmp -in lmp_md.bnnp
```

The script utilizes `hybrid/overlay` to superimpose both the neural network potential (`lammps_force.pt`) and the Born Effective Charge model (`lammps_born.pt`) simultaneously at runtime.
