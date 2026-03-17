#!/bin/bash
cd /tmp/lammps-stable_2Aug2023_update3
./src/USER-BPNN-TORCH/patch_lammps.sh /tmp/lammps-stable_2Aug2023_update3
cd build
rm -rf *
cmake ../cmake -DPKG_USER-BPNN-TORCH=yes -DCMAKE_PREFIX_PATH=`python -c 'import torch;print(torch.utils.cmake_prefix_path)'`
make -j8
cd ../../
mkdir -p md_test
cp /app/md_example/* md_test/
cp /app/models/*.pt md_test/
cd md_test
/tmp/lammps-stable_2Aug2023_update3/build/lmp -in lmp_md.bnnp
