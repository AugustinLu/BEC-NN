# CMake integration for LAMMPS

# Find PyTorch package
find_package(Torch REQUIRED)

if (TORCH_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()

# We explicitly set properties ONLY on our specific file to avoid polluting
# LAMMPS's global include directories with PyTorch headers (which cause massive
# macro collisions and undefined references in `memory.cpp`, `force.cpp`, etc.).

# Fetch the current source directory so we know where pair_bpnn_torch.cpp lives.
# In LAMMPS, package sources are copied to src/ before compilation.
set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pair_bpnn_torch.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${TORCH_INCLUDE_DIRS}")

# Since the executable requires PyTorch libraries to link but does not need its headers globally,
# we only inject the link flags to the execution stage via the global Linker flags.

# Append PyTorch libraries to global linker flags so `lmp` picks them up automatically without polluting `lammps` target objects.
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -L${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10" CACHE STRING "" FORCE)
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -L${TORCH_INSTALL_PREFIX}/lib -ltorch -ltorch_cpu -lc10" CACHE STRING "" FORCE)

if(torch_cuda_FOUND OR TORCH_CUDA_LIBRARIES)
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ltorch_cuda -lcudart" CACHE STRING "" FORCE)
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -ltorch_cuda -lcudart" CACHE STRING "" FORCE)
endif()
