# This file is used by LAMMPS CMake system if PKG_USER-BPNN-TORCH=yes

find_package(Torch REQUIRED)

if (TORCH_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()

# PyTorch requires c++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Add headers and compile options to liblammps
if(TARGET lammps)
  target_include_directories(lammps PUBLIC "${TORCH_INCLUDE_DIRS}")
  target_compile_options(lammps PUBLIC "${TORCH_CXX_FLAGS}")
  target_link_libraries(lammps PUBLIC "${TORCH_LIBRARIES}")
endif()

# The crucial step: append to CMAKE_EXE_LINKER_FLAGS so the final `lmp` executable
# receives the required PyTorch dynamic library linking flags automatically.
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ltorch -ltorch_cpu -lc10 -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -L${TORCH_INSTALL_PREFIX}/lib")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -ltorch -ltorch_cpu -lc10 -Wl,-rpath,${TORCH_INSTALL_PREFIX}/lib -L${TORCH_INSTALL_PREFIX}/lib")

if(torch_cuda_FOUND OR TORCH_CUDA_LIBRARIES)
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ltorch_cuda -lcudart")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -ltorch_cuda -lcudart")
endif()

message(STATUS "Found Torch: ${TORCH_LIBRARIES}")
