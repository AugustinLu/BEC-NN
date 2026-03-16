cmake_minimum_required(VERSION 3.1)

find_package(Torch REQUIRED)

if(TARGET lammps)
  target_include_directories(lammps PRIVATE "${TORCH_INCLUDE_DIRS}")
  target_link_libraries(lammps PRIVATE "${TORCH_LIBRARIES}")
  target_compile_options(lammps PRIVATE "${TORCH_CXX_FLAGS}")
endif()
