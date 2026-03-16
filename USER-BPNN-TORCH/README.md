# USER-BPNN-TORCH Package

This package allows using existing `lammps_force.nnp` models natively on GPU via LibTorch (PyTorch C++ API). It is designed to work efficiently similarly to SevenNet by offloading the entire symmetry function and Multi-layer Perceptron logic to the GPU.

## Step 1: Serialize the Model

First, you must convert your `.nnp` text file into a TorchScript `.pt` file using the provided Python script `nnp2torch.py`. This script extracts all G2/G5 parameters and weights and constructs a static computation graph.

```bash
pip install torch numpy
python nnp2torch.py lammps_force.nnp lammps_force.pt
```

## Step 2: Compile LAMMPS

1. Copy the `USER-BPNN-TORCH` folder into the LAMMPS `src/` directory.
2. Run `make yes-USER-BPNN-TORCH`.
3. Link LAMMPS against LibTorch. When using CMake to compile LAMMPS, you need to provide the path to LibTorch:

```bash
cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch -DPKG_USER-BPNN-TORCH=yes ../cmake
make -j
```

## Step 3: Use the Pair Style

Modify your LAMMPS script to load the `.pt` file:

```lammps
pair_style bpnn/torch
pair_coeff * * lammps_force.pt Zr O
```

The plugin will automatically identify whether to use CUDA (if LibTorch is compiled with CUDA support and a GPU is available).

## Compatibility with BEC Neural Network
The same pipeline works for `lammps_born.nnp`. The PyTorch module outputs a per-atom scalar value when evaluated, which for the born model corresponds to the effective charge.
