# This file ensures that the package is correctly integrated into LAMMPS CMake

find_package(Torch REQUIRED)

if (TORCH_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()

# PyTorch requires c++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Instead of using TARGET properties on lammps/lmp which are complex due to LAMMPS' CMake structure,
# we directly inject PyTorch flags into the global CMake variables. This guarantees all targets
# (including the final `lmp` executable) receive the necessary include and link flags.

include_directories(${TORCH_INCLUDE_DIRS})
link_directories(${TORCH_INSTALL_PREFIX}/lib)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10")

# If CUDA is active in Torch, link CUDA libraries as well
if(torch_cuda_FOUND OR TORCH_CUDA_LIBRARIES)
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ltorch_cuda -lcudart")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -ltorch_cuda -lcudart")
endif()
