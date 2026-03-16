cmake_minimum_required(VERSION 3.1)

# Find PyTorch
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# We don't define an executable here, this is meant to be included by LAMMPS.
# LAMMPS's CMake will handle the compilation of the cpp files in this directory.
# We just need to ensure that the LAMMPS target links against Torch.

# Note: In modern LAMMPS, package dependencies are often handled in the main CMakeLists.txt
# or via specific cmake/Modules/Find*.cmake scripts.
# However, providing a CMakeLists.txt here can be useful for standalone building of tests.
