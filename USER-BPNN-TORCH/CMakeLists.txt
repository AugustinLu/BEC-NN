cmake_minimum_required(VERSION 3.1)

find_package(Torch REQUIRED)

if(TARGET lammps)
  target_include_directories(lammps PUBLIC "${TORCH_INCLUDE_DIRS}")
  target_link_libraries(lammps PUBLIC "${TORCH_LIBRARIES}")
  target_compile_options(lammps PUBLIC "${TORCH_CXX_FLAGS}")

  if (TORCH_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=0")
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
  endif()

  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
endif()
