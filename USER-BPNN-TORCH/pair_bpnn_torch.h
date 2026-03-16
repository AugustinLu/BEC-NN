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

// Forward declaration of PyTorch's Module struct to avoid including heavy
// torch headers in style_pair.h which is compiled by force.cpp and other files.
namespace torch {
  namespace jit {
    namespace script {
      struct Module;
    }
  }
}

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

  void* module_ptr; // Store the torch::jit::script::Module as void* to hide it from headers
  int module_loaded;
  int nlocal_max;
  int *map;                     // mapping from atom types to BPNN elements
  int nelements;                // # of elements
  char **elements;              // names of elements
};

}

#endif
#endif
