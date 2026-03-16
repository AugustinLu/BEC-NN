/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov
------------------------------------------------------------------------- */

#include "atom.h"
#include "comm.h"
#include "force.h"
#include "memory.h"
#include "error.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "update.h"
#include "pair_bpnn_torch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// PyTorch headers must come after LAMMPS headers to avoid macro conflicts,
// but they MUST come before the implementation logic of PairBPNNTorch
// because it dereferences the incomplete struct Module forward-declared in the header.
#include <torch/torch.h>
#include <torch/script.h>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

PairBPNNTorch::PairBPNNTorch(class LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;

  nelements = 0;
  elements = nullptr;
  map = nullptr;

  cutmax = 0.0;
  module_ptr = nullptr;
  module_loaded = 0;
  nlocal_max = 0;
}

/* ---------------------------------------------------------------------- */

PairBPNNTorch::~PairBPNNTorch()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    delete [] map;
    for (int i = 0; i < nelements; i++) delete [] elements[i];
    delete [] elements;
  }

  if (module_ptr) {
    auto m = static_cast<torch::jit::script::Module*>(module_ptr);
    delete m;
  }
}

/* ---------------------------------------------------------------------- */

void PairBPNNTorch::compute(int eflag, int vflag)
{
  if (eflag || vflag) ev_setup(eflag, vflag);
  else evflag = vflag_fdotr = 0;

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int nall = nlocal + atom->nghost;
  int newton_pair = force->newton_pair;
  int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  if (nall == 0) return;

  // Prepare input tensors for PyTorch
  std::vector<double> coords_vec;
  std::vector<int64_t> types_vec;

  // To evaluate forces via autograd, we need the coordinates to require grad.
  // We'll pass all atoms (local + ghost) to PyTorch.
  coords_vec.reserve(nall * 3);
  types_vec.reserve(nall);

  for (int i = 0; i < nall; i++) {
    coords_vec.push_back(x[i][0]);
    coords_vec.push_back(x[i][1]);
    coords_vec.push_back(x[i][2]);
    types_vec.push_back(map[type[i]]);
  }

  // Create PyTorch tensors
  torch::TensorOptions options_coords = torch::TensorOptions().dtype(torch::kFloat64).requires_grad(true);
  torch::Tensor coords_tensor = torch::from_blob(coords_vec.data(), {nall, 3}, torch::kFloat64).clone();
  coords_tensor.requires_grad_(true);

  torch::Tensor types_tensor = torch::from_blob(types_vec.data(), {nall}, torch::kInt64).clone();

  // Construct edge list (i, j) for neighbors.
  // We use the default half list from LAMMPS but mirror the edges
  // so the BPNN sees the full neighborhood.
  std::vector<int64_t> edge_src;
  std::vector<int64_t> edge_dst;

  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    int jnum = numneigh[i];
    int *jlist = firstneigh[i];

    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj];
      j &= NEIGHMASK;

      double delx = x[i][0] - x[j][0];
      double dely = x[i][1] - x[j][1];
      double delz = x[i][2] - x[j][2];
      double rsq = delx*delx + dely*dely + delz*delz;

      if (rsq < cutmax * cutmax) {
        edge_src.push_back(i);
        edge_dst.push_back(j);
        // mirror the edge
        edge_src.push_back(j);
        edge_dst.push_back(i);
      }
    }
  }

  torch::Tensor edge_index = torch::zeros({2, (int64_t)edge_src.size()}, torch::kInt64);
  if (edge_src.size() > 0) {
    memcpy(edge_index[0].data_ptr(), edge_src.data(), edge_src.size() * sizeof(int64_t));
    memcpy(edge_index[1].data_ptr(), edge_dst.data(), edge_dst.size() * sizeof(int64_t));
  }

  auto m = static_cast<torch::jit::script::Module*>(module_ptr);

  // Move to GPU if available (assuming model is on GPU)
  auto params_begin = m->parameters().begin();
  if (params_begin != m->parameters().end()) {
    torch::Device device = (*params_begin).device();
    coords_tensor = coords_tensor.to(device);
    types_tensor = types_tensor.to(device);
    edge_index = edge_index.to(device);
  }

  // Run PyTorch model
  std::vector<torch::jit::IValue> inputs;
  inputs.push_back(coords_tensor);
  inputs.push_back(types_tensor);
  inputs.push_back(edge_index);
  inputs.push_back((int64_t)nlocal);

  // Forward pass
  torch::Tensor energy_tensor = m->forward(inputs).toTensor();

  // Backward pass to get forces
  energy_tensor.backward();

  torch::Tensor forces_tensor = coords_tensor.grad().to(torch::kCPU);
  auto forces_accessor = forces_tensor.accessor<double, 2>();

  double energy_val = energy_tensor.item<double>();
  if (eflag_global) eng_vdwl += energy_val;

  // Extract forces
  // Since PyTorch graph calculates sum(E[:nlocal]), grads will only flow to
  // atoms whose coordinates affected the energy of local atoms.
  for (int i = 0; i < nlocal; i++) {
    f[i][0] -= forces_accessor[i][0];
    f[i][1] -= forces_accessor[i][1];
    f[i][2] -= forces_accessor[i][2];
  }

  if (newton_pair) {
    for (int i = nlocal; i < nall; i++) {
      f[i][0] -= forces_accessor[i][0];
      f[i][1] -= forces_accessor[i][1];
      f[i][2] -= forces_accessor[i][2];
    }
  }

  // Calculate virials if requested
  if (vflag_fdotr) virial_fdotr_compute();
}

/* ---------------------------------------------------------------------- */

void PairBPNNTorch::allocate()
{
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag,n+1,n+1,"pair:setflag");
  memory->create(cutsq,n+1,n+1,"pair:cutsq");

  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++)
      setflag[i][j] = 0;
}

/* ---------------------------------------------------------------------- */

void PairBPNNTorch::settings(int narg, char **arg)
{
  if (narg != 0) error->all(FLERR,"Illegal pair_style command");
}

/* ---------------------------------------------------------------------- */

void PairBPNNTorch::coeff(int narg, char **arg)
{
  if (!allocated) allocate();

  if (narg < 3) error->all(FLERR,"Incorrect args for pair coefficients");

  // Ensure I,J args are * *
  if (strcmp(arg[0],"*") != 0 || strcmp(arg[1],"*") != 0)
    error->all(FLERR,"Incorrect args for pair coefficients");

  read_file(arg[2]);

  int n = atom->ntypes;

  // Read elements mapping
  int nnelements = narg - 3;
  if (nnelements < 1) error->all(FLERR,"Incorrect args for pair coefficients");

  map = new int[n+1];
  for (int i = 1; i <= n; i++) map[i] = -1;

  nelements = nnelements;
  elements = new char*[nelements];
  for (int i = 0; i < nelements; i++) {
    elements[i] = new char[strlen(arg[3+i])+1];
    strcpy(elements[i],arg[3+i]);

    // We map LAMMPS atom types to model elements [0, 1]
    // The PyTorch script assumes type 0 and type 1
    // Usually mapping is just i
    for (int itype = 1; itype <= n; itype++) {
      // Just a simple sequential mapping for now, or match element name
      map[itype] = itype - 1; // Assuming 1=0, 2=1
    }
  }

  // Set setflag
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++)
      setflag[i][j] = 1;
}

/* ---------------------------------------------------------------------- */

void PairBPNNTorch::read_file(char *file)
{
  torch::jit::script::Module *m = new torch::jit::script::Module();

  if (comm->me == 0) {
    try {
      *m = torch::jit::load(file);
      module_loaded = 1;

      // Attempt to move to GPU
      if (torch::cuda::is_available()) {
        m->to(torch::kCUDA);
      }
    }
    catch (const c10::Error& e) {
      error->one(FLERR,"Error loading PyTorch model");
    }
  }

  // Wait for rank 0 to finish loading
  MPI_Bcast(&module_loaded,1,MPI_INT,0,world);
  if (!module_loaded) {
    delete m;
    error->all(FLERR,"Error loading PyTorch model");
  }

  // If rank > 0, we must also load it
  if (comm->me != 0) {
    try {
      *m = torch::jit::load(file);
      if (torch::cuda::is_available()) {
        m->to(torch::kCUDA);
      }
    }
    catch (const c10::Error& e) {
      delete m;
      error->one(FLERR,"Error loading PyTorch model on rank > 0");
    }
  }

  try {
    auto attr = m->attr("cutoff").toDouble();
    cutmax = attr;
  } catch (...) {
    cutmax = 7.0; // Fallback
  }

  module_ptr = static_cast<void*>(m);
}

/* ---------------------------------------------------------------------- */

void PairBPNNTorch::init_style()
{
  if (force->newton_pair == 0)
    error->all(FLERR,"Pair style bpnn/torch requires newton pair on");

  // We can use the default half list because we reconstruct the full list
  // inside compute() or inside the Python script.
  int irequest = neighbor->request(this,instance_me);
}

/* ---------------------------------------------------------------------- */

double PairBPNNTorch::init_one(int i, int j)
{
  return cutmax;
}
