#!/bin/bash

LAMMPS_DIR=$1

if [ -z "$LAMMPS_DIR" ]; then
  echo "Usage: ./patch_lammps.sh /path/to/lammps"
  kill -s TERM $$
fi

if [ ! -d "$LAMMPS_DIR" ]; then
  echo "Error: LAMMPS directory $LAMMPS_DIR does not exist."
  kill -s TERM $$
fi

CMAKE_FILE="$LAMMPS_DIR/cmake/CMakeLists.txt"
if [ ! -f "$CMAKE_FILE" ]; then
  echo "Error: $CMAKE_FILE not found."
  kill -s TERM $$
fi

echo "Copying USER-BPNN-TORCH to $LAMMPS_DIR/src/"
cp -r $(dirname "$0") $LAMMPS_DIR/src/

FIND_PACKAGE_MODULE="$LAMMPS_DIR/cmake/Modules/Packages/FindUSER-BPNN-TORCH.cmake"
echo "Creating $FIND_PACKAGE_MODULE"

cat << 'CMAKE_SCRIPT' > "$FIND_PACKAGE_MODULE"
# This file is used by LAMMPS CMake system when configuring the USER-BPNN-TORCH package.
set(USER-BPNN-TORCH_FOUND ON)

find_package(Torch REQUIRED)
if (TORCH_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()

# Apply Include directories precisely to the C++ implementation file
set_property(SOURCE ${LAMMPS_SOURCE_DIR}/src/USER-BPNN-TORCH/pair_bpnn_torch.cpp APPEND PROPERTY INCLUDE_DIRECTORIES ${TORCH_INCLUDE_DIRS})
set_source_files_properties(${LAMMPS_SOURCE_DIR}/src/USER-BPNN-TORCH/pair_bpnn_torch.cpp PROPERTIES COMPILE_FLAGS "${TORCH_CXX_FLAGS}")

# Append LibTorch linker flags
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -L${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -L${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10")

if(torch_cuda_FOUND OR TORCH_CUDA_LIBRARIES)
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ltorch_cuda -lcudart")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -ltorch_cuda -lcudart")
endif()

# We MUST add our package C++ source file explicitly into LAMMPS_SOURCES.
# If we do not, CMake will entirely ignore the file during execution!
list(APPEND LAMMPS_SOURCES ${LAMMPS_SOURCE_DIR}/src/USER-BPNN-TORCH/pair_bpnn_torch.cpp)

# We must append the header manually so the generic style_pair.h
# automatically recognizes the Pair Style identifier
file(APPEND ${CMAKE_CURRENT_BINARY_DIR}/styles/style_pair.h "#include \"../USER-BPNN-TORCH/pair_bpnn_torch.h\"\n")
CMAKE_SCRIPT

echo "Patch successful! Proceed with standard CMake configuration!"
