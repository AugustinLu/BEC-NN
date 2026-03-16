# USER-BPNN-TORCH Package

This package allows using existing `lammps_force.nnp` models natively on GPU via LibTorch (PyTorch C++ API). It is designed to work efficiently similarly to SevenNet by offloading the entire symmetry function and Multi-layer Perceptron logic to the GPU.

## Step 1: Serialize the Model

First, you must convert your `.nnp` text file into a TorchScript `.pt` file using the provided Python script `nnp2torch.py`. This script extracts all G2/G5 parameters and weights and constructs a static computation graph.

```bash
pip install torch numpy
python nnp2torch.py lammps_force.nnp lammps_force.pt
```

## Step 2: Compile LAMMPS

To automatically link PyTorch to LAMMPS's core executable using CMake, you must run the included patch script. This script automatically applies the `find_package(Torch)` configuration to LAMMPS's root CMake.

1. Patch LAMMPS with the package:
```bash
./USER-BPNN-TORCH/patch_lammps.sh /path/to/lammps
```

2. Enable the package inside LAMMPS `src/`:
```bash
cd /path/to/lammps/src
make yes-USER-BPNN-TORCH
```

3. Ensure PyTorch's MKL dependencies are present in your Conda environment:
```bash
conda install mkl-include -c defaults
```

4. Configure CMake with the path to PyTorch and MKL:
```bash
cd ../build
cmake ../cmake \
      -DPKG_USER-BPNN-TORCH=yes \
      -DCMAKE_PREFIX_PATH=`python -c 'import torch;print(torch.utils.cmake_prefix_path)'` \
      -DMKL_INCLUDE_DIR=$CONDA_PREFIX/include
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
