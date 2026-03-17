# FindUSER-BPNN-TORCH.cmake
# This file tells LAMMPS how to link against PyTorch when PKG_USER-BPNN-TORCH is enabled.

if(NOT Torch_DIR)
  # Attempt to find Torch if not explicitly set
  execute_process(
    COMMAND python3 -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE Torch_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
endif()

find_package(Torch REQUIRED)
set(Torch_FOUND TRUE)

message(STATUS "Found Torch: ${TORCH_LIBRARIES}")

# Give LAMMPS the necessary flags
set(USER-BPNN-TORCH_INCLUDE_DIRS ${TORCH_INCLUDE_DIRS})
set(USER-BPNN-TORCH_LIBRARIES ${TORCH_LIBRARIES})

# To avoid CXX11 ABI issues (Torch is often built with old CXX11 ABI, while LAMMPS might be new, or vice versa)
# PyTorch usually defines the necessary CXX flags:
set(USER-BPNN-TORCH_CXX_FLAGS "${TORCH_CXX_FLAGS}")
