# BEC-NN data preparation and training 

## Overview

This repository contains source code, scripts, and Makefiles to prepare training data from VASP outputs, compute descriptors, train a neural-network for Born effective charge prediction, and produce a LAMMPS-compatible potential file.

For the training procedure used for energies and forces, see https://github.com/shimizu00000/born-effective-charge-nn/.

## Build requirements
- Compilers: GNU or Intel 
- Packages/libraries: BLAS and MPI
- Parallelism: Steps marked Multi core can be accelerated with MPI


## Quick build
- GNU: make
- Intel: make -f Makefile.intel
- Clean: make clean or make -f Makefile.intel clean

## Workflow steps

| Step | Needed files | What it does | Multi core |
|---|---|---|:---:|
| step_1 | `input_tag.dat` | Collect data from VASP outputs and place results in `data_nnp` (requires `OUTCAR`, `XDATCAR`, `OSZICAR`) | No |
| step_2 | `input_tag.dat` | Separate info, positions, energy, born/forces into `data_binary` | No |
| step_3 | `input_nnp.dat; param_nnp.dat` | Calculate descriptors | Yes |
| step_4 | `input_tag.dat; input_nnp.dat` | Get max/min of descriptors | No |
| step_5 | `input_tag_training.dat; input_nnp.dat` | Train neural network | Yes |
| step_6 | `input_nnp.dat` | Create LAMMPS-compatible potential file | No |


Note: Step 1 expects OUTCAR, XDATCAR, and OSZICAR to be present in the working directory.

- Contact: lu.augustin@cello.t.u-tokyo.ac.jp
