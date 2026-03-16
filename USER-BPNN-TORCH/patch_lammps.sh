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

if(TARGET lammps)
  target_include_directories(lammps PUBLIC \${TORCH_INCLUDE_DIRS})
  target_link_libraries(lammps PUBLIC \${TORCH_LIBRARIES})
  target_compile_options(lammps PUBLIC \${TORCH_CXX_FLAGS})
endif()

if(TARGET lmp)
  target_include_directories(lmp PUBLIC \${TORCH_INCLUDE_DIRS})
  target_link_libraries(lmp PUBLIC \${TORCH_LIBRARIES})
  target_compile_options(lmp PUBLIC \${TORCH_CXX_FLAGS})
endif()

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
