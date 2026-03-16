/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS

PairStyle(bpnn/torch,PairBPNNTorch)

#else

#ifndef LMP_PAIR_BPNN_TORCH_H
#define LMP_PAIR_BPNN_TORCH_H

#include "pair.h"

#include <torch/torch.h>
#include <torch/script.h>

namespace LAMMPS_NS {

class PairBPNNTorch : public Pair {
 public:
  PairBPNNTorch(class LAMMPS *);
  virtual ~PairBPNNTorch();
  virtual void compute(int, int);
  void settings(int, char **);
  void coeff(int, char **);
  void init_style();
  double init_one(int, int);
  void read_file(char *);

 protected:
  void allocate();

  double cutmax;

  torch::jit::script::Module module;
  int module_loaded;
  int nlocal_max;
  int *map;                     // mapping from atom types to BPNN elements
  int nelements;                // # of elements
  char **elements;              // names of elements
};

}

#endif
#endif
