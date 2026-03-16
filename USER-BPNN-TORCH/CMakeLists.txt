# This file ensures that the package is correctly integrated into LAMMPS CMake

find_package(Torch REQUIRED)

if (TORCH_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
  add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()

# PyTorch requires c++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Add headers and compile options to liblammps
target_include_directories(lammps PUBLIC "${TORCH_INCLUDE_DIRS}")
target_compile_options(lammps PUBLIC "${TORCH_CXX_FLAGS}")
target_link_libraries(lammps PUBLIC "${TORCH_LIBRARIES}")

# Add the same headers and compile options to lmp executable
if(TARGET lmp)
  target_include_directories(lmp PUBLIC "${TORCH_INCLUDE_DIRS}")
  target_compile_options(lmp PUBLIC "${TORCH_CXX_FLAGS}")
  target_link_libraries(lmp PUBLIC "${TORCH_LIBRARIES}")
endif()

# We need to manually set the RPATH for PyTorch libraries so they are found at runtime
get_filename_component(TORCH_LIB_DIR "${TORCH_INSTALL_PREFIX}/lib" ABSOLUTE)
set_property(TARGET lammps APPEND PROPERTY BUILD_RPATH "${TORCH_LIB_DIR}")
if(TARGET lmp)
  set_property(TARGET lmp APPEND PROPERTY BUILD_RPATH "${TORCH_LIB_DIR}")
endif()
