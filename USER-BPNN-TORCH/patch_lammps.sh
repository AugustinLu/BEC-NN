#!/bin/bash

# Ensure a path argument is provided
if [ -z "$1" ]; then
  echo "Usage: ./patch_lammps.sh /path/to/lammps"
  kill -s TERM $$
fi

LAMMPS_DIR=$1
CMAKE_FILE="$LAMMPS_DIR/cmake/CMakeLists.txt"
PKG_DIR="$LAMMPS_DIR/src/USER-BPNN-TORCH"

if [ ! -d "$LAMMPS_DIR" ]; then
  echo "Error: LAMMPS directory $LAMMPS_DIR does not exist."
  kill -s TERM $$
fi

if [ ! -f "$CMAKE_FILE" ]; then
  echo "Error: $CMAKE_FILE not found."
  kill -s TERM $$
fi

echo "Copying USER-BPNN-TORCH to $LAMMPS_DIR/src/"
cp -r $(dirname "$0") $LAMMPS_DIR/src/

# Define the PyTorch injection block
TORCH_BLOCK="
# --- PyTorch Integration for USER-BPNN-TORCH ---
find_package(Torch REQUIRED)
if (TORCH_CXX_FLAGS MATCHES \"-D_GLIBCXX_USE_CXX11_ABI=0\")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the correct relative traversal to find LAMMPS's root directory from the cmake/ folder
set(LAMMPS_ROOT_DIR \${CMAKE_CURRENT_LIST_DIR}/..)

# Apply include and compile options explicitly only to the pair style source
# file to prevent PyTorch's heavy macros from polluting LAMMPS internal headers
# (like memory.h and force.h) and breaking the global compiler.
set_property(SOURCE \${LAMMPS_ROOT_DIR}/src/pair_bpnn_torch.cpp APPEND PROPERTY INCLUDE_DIRECTORIES \${TORCH_INCLUDE_DIRS})
set_source_files_properties(\${LAMMPS_ROOT_DIR}/src/pair_bpnn_torch.cpp PROPERTIES COMPILE_FLAGS \"\${TORCH_CXX_FLAGS}\")

# Inject PyTorch libraries into the execution target (the 'lmp' binary)
# and the shared library target ('liblammps.so') without propagating include paths.
set(CMAKE_EXE_LINKER_FLAGS \"\${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath,\${TORCH_INSTALL_PREFIX}/lib -L\${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10\")
set(CMAKE_SHARED_LINKER_FLAGS \"\${CMAKE_SHARED_LINKER_FLAGS} -Wl,-rpath,\${TORCH_INSTALL_PREFIX}/lib -L\${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10\")

if(torch_cuda_FOUND OR TORCH_CUDA_LIBRARIES)
  set(CMAKE_EXE_LINKER_FLAGS \"\${CMAKE_EXE_LINKER_FLAGS} -ltorch_cuda -lcudart\")
  set(CMAKE_SHARED_LINKER_FLAGS \"\${CMAKE_SHARED_LINKER_FLAGS} -ltorch_cuda -lcudart\")
endif()

# Since we don't have a formal FindPackage configuration module inside cmake/Modules/,
# CMake will ignore the package file regardless of 'make yes-USER-BPNN-TORCH'.
# We explicitly append the file to LAMMPS' global compilation sources to guarantee inclusion.
list(APPEND LAMMPS_SOURCES \${LAMMPS_ROOT_DIR}/src/pair_bpnn_torch.cpp)

# And inject the pair style into the generated style_pair.h header
# so LAMMPS registers the PairBPNNTorch class globally at runtime!
# By using just \"pair_bpnn_torch.h\", GCC will automatically find it inside LAMMPS's
# generic include paths (-I.../src/) during the build of force.cpp.
file(APPEND \${CMAKE_CURRENT_BINARY_DIR}/styles/style_pair.h \"#include \\\"pair_bpnn_torch.h\\\"\\n\")
# -----------------------------------------------
"

# Check if already patched
if grep -q "PyTorch Integration for USER-BPNN-TORCH" "$CMAKE_FILE"; then
  echo "LAMMPS CMakeLists.txt is already patched."
else
  echo "Patching $CMAKE_FILE to include PyTorch dependencies globally..."

  # Append PyTorch libraries to LAMMPS CMake process
  echo "$TORCH_BLOCK" >> "$CMAKE_FILE"
  echo "Patch successful!"
fi

echo "Run 'make yes-USER-BPNN-TORCH' inside $LAMMPS_DIR/src/ and proceed with standard CMake compilation."
