# Testing md_torch on f-gpu-port

This folder contains a fully working test of the PyTorch C++ NNP and BEC-NN port integrated into LAMMPS.

## 1. Setup Python and PyTorch Environment
First, ensure you have PyTorch installed with the libtorch headers. Since you are on Ubuntu 24.04 with an NVIDIA Titan V (CUDA 12.4), you should install the latest stable PyTorch with CUDA support (e.g. 2.5.1):
```bash
pip install torch torchvision torchaudio numpy
```

Now, convert the legacy `.nnp` parameters into compiled `.pt` PyTorch models:
```bash
python convert_nnp_to_pt.py
```
This script reads `models/lammps_force.nnp` and `models/lammps_born.nnp` and exports `models/nnp_torch.pt` and `models/bec_torch.pt`.

## 2. Download and Compile LAMMPS
You need to compile LAMMPS locally, embedding our new `USER-BPNN-TORCH` package.

```bash
# Clone LAMMPS
git clone --depth 1 -b stable_2Aug2023_update3 https://github.com/lammps/lammps.git /tmp/lammps

# Copy our PyTorch pair styles into the LAMMPS source
cp -r lammps-interfaces/USER-BPNN-TORCH /tmp/lammps/src/

# Instruct LAMMPS to install our package before generating the CMake build tree
cd /tmp/lammps/src
make yes-USER-BPNN-TORCH

# Patch LAMMPS's core CMakeLists.txt to properly link LibTorch when our package is enabled
cat << 'EOF' >> /tmp/lammps/cmake/CMakeLists.txt

if(PKG_USER-BPNN-TORCH)
  find_package(Torch REQUIRED PATHS $ENV{CMAKE_PREFIX_PATH})
  target_include_directories(lammps PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(lammps PRIVATE ${TORCH_LIBRARIES})
  target_compile_definitions(lammps PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
  if(NOT MKL_INCLUDE_DIR)
    set(MKL_INCLUDE_DIR "")
  endif()
endif()
EOF

# Configure and compile LAMMPS using CMake
mkdir /tmp/lammps/build && cd /tmp/lammps/build

# Export the LibTorch CMake bindings from your Python environment
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")

cmake ../cmake -DPKG_USER-BPNN-TORCH=yes -DCMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH -DCMAKE_CXX_STANDARD=17 -DMKL_INCLUDE_DIR=/usr/include
make -j8
```

## 3. Run the Simulation
Now you can execute the test case directly:
```bash
cd md_torch
cp ../models/*.pt ./
cp ../models/*.nnp ./

/tmp/lammps/build/lmp -in lmp_md.bnnp
```

The script is configured to use:
```lammps
pair_style hybrid/overlay nnp_torch bec_torch
pair_coeff * * nnp_torch lammps_force.nnp nnp_torch.pt Zr O
pair_coeff * * bec_torch lammps_born.nnp bec_torch.pt Zr O
```

If your NVIDIA GPU is properly detected by `libtorch`, the console will output:
`PairNNPTorch loaded model onto CUDA.`
`PairBECTorch loaded model onto CUDA.`