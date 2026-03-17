/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Aidan Thompson (SNL)
------------------------------------------------------------------------- */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "pair_nnp_torch.h"
#include "atom.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "force.h"
#include "comm.h"
#include "memory.h"
#include "error.h"

#include <torch/torch.h>
#include <torch/script.h>

#include "math_const.h"

using namespace LAMMPS_NS;
using namespace MathConst;

#define MAXLINE 2048 //1024
#define DELTA 4

/* ---------------------------------------------------------------------- */

PairNNPTorch::PairNNPTorch(LAMMPS *lmp) : Pair(lmp), model(nullptr), pt_model_file(nullptr)
{

  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;

  nelements = 0;
  elements = NULL;
  nparams = maxparam = 0;
  params = NULL;
  elem2param = NULL;
  map = NULL;

  maxshort = 10;
  neighshort = NULL;

  g_a = NULL;
  g_b = NULL;
  layer_a = NULL;
  layer_b = NULL;
  weight_a = NULL;
  weight_b = NULL;
  eta2_a_a = NULL;
  eta2_a_b = NULL;
  rs2_a_a = NULL;
  rs2_a_b = NULL;
  eta5_a_aa = NULL;
  eta5_a_ab = NULL;
  eta5_a_bb = NULL;
  theta5_a_aa = NULL;
  theta5_a_ab = NULL;
  theta5_a_bb = NULL;
  zeta5_a_aa = NULL;
  zeta5_a_ab = NULL;
  zeta5_a_bb = NULL;
  lambda5_a_aa = NULL;
  lambda5_a_ab = NULL;
  lambda5_a_bb = NULL;
  eta2_b_a = NULL;
  eta2_b_b = NULL;
  rs2_b_a = NULL;
  rs2_b_b = NULL;
  eta5_b_aa = NULL;
  eta5_b_ab = NULL;
  eta5_b_bb = NULL;
  theta5_b_aa = NULL;
  theta5_b_ab = NULL;
  theta5_b_bb = NULL;
  zeta5_b_aa = NULL;
  zeta5_b_ab = NULL;
  zeta5_b_bb = NULL;
  lambda5_b_aa = NULL;
  lambda5_b_ab = NULL;
  lambda5_b_bb = NULL;
  g2_a_a_max = NULL;
  g2_a_b_max = NULL;
  g5_a_aa_max = NULL;
  g5_a_ab_max = NULL;
  g5_a_bb_max = NULL;
  g2_b_a_max = NULL;
  g2_b_b_max = NULL;
  g5_b_aa_max = NULL;
  g5_b_ab_max = NULL;
  g5_b_bb_max = NULL;
  g2_a_a_min = NULL;
  g2_a_b_min = NULL;
  g5_a_aa_min = NULL;
  g5_a_ab_min = NULL;
  g5_a_bb_min = NULL;
  g2_b_a_min = NULL;
  g2_b_b_min = NULL;
  g5_b_aa_min = NULL;
  g5_b_ab_min = NULL;
  g5_b_bb_min = NULL;
  g2_a_a = NULL;
  g2_a_b = NULL;
  g5_a_aa = NULL;
  g5_a_ab = NULL;
  g5_a_bb = NULL;
  g2_b_a = NULL;
  g2_b_b = NULL;
  g5_b_aa = NULL;
  g5_b_ab = NULL;
  g5_b_bb = NULL;
  g2_deriv_a_a = NULL;
  g2_deriv_a_b = NULL;
  g5_deriv_a_aa = NULL;
  g5_deriv_a_ab = NULL;
  g5_deriv_a_bb = NULL;
  g2_deriv_b_a = NULL;
  g2_deriv_b_b = NULL;
  g5_deriv_b_aa = NULL;
  g5_deriv_b_ab = NULL;
  g5_deriv_b_bb = NULL;
  hidden_a = NULL;
  hidden_b = NULL;
  input_a = NULL;
  input_b = NULL;
  dGdx_a = NULL;
  dGdy_a = NULL;
  dGdz_a = NULL;
  dGdx_b = NULL;
  dGdy_b = NULL;
  dGdz_b = NULL;


}

/* ----------------------------------------------------------------------
   check if allocated, since class can be destructed when incomplete
------------------------------------------------------------------------- */

PairNNPTorch::~PairNNPTorch()
{

  if (copymode) return;

  if (model) delete model;
  if (pt_model_file) delete [] pt_model_file;

  if (elements)
    for (int i = 0; i < nelements; i++) delete [] elements[i];

  delete [] elements;
  memory->destroy(params);
  memory->destroy(elem2param);

  memory->destroy(g_a);
  memory->destroy(g_b);
  memory->destroy(layer_a);
  memory->destroy(layer_b);
  memory->destroy(weight_a);
  memory->destroy(weight_b);
  memory->destroy(eta2_a_a);
  memory->destroy(eta2_a_b);
  memory->destroy(eta2_b_a);
  memory->destroy(eta2_b_b);
  memory->destroy(rs2_a_a);
  memory->destroy(rs2_a_b);
  memory->destroy(rs2_b_a);
  memory->destroy(rs2_b_b);
  memory->destroy(eta5_a_aa);
  memory->destroy(eta5_a_ab);
  memory->destroy(eta5_a_bb);
  memory->destroy(eta5_b_aa);
  memory->destroy(eta5_b_ab);
  memory->destroy(eta5_b_bb);
  memory->destroy(theta5_a_aa);
  memory->destroy(theta5_a_ab);
  memory->destroy(theta5_a_bb);
  memory->destroy(theta5_b_aa);
  memory->destroy(theta5_b_ab);
  memory->destroy(theta5_b_bb);
  memory->destroy(zeta5_a_aa);
  memory->destroy(zeta5_a_ab);
  memory->destroy(zeta5_a_bb);
  memory->destroy(zeta5_b_aa);
  memory->destroy(zeta5_b_ab);
  memory->destroy(zeta5_b_bb);
  memory->destroy(lambda5_a_aa);
  memory->destroy(lambda5_a_ab);
  memory->destroy(lambda5_a_bb);
  memory->destroy(lambda5_b_aa);
  memory->destroy(lambda5_b_ab);
  memory->destroy(lambda5_b_bb);
  memory->destroy(g2_a_a_max);
  memory->destroy(g2_a_b_max);
  memory->destroy(g5_a_aa_max);
  memory->destroy(g5_a_ab_max);
  memory->destroy(g5_a_bb_max);
  memory->destroy(g2_b_a_max);
  memory->destroy(g2_b_b_max);
  memory->destroy(g5_b_aa_max);
  memory->destroy(g5_b_ab_max);
  memory->destroy(g5_b_bb_max);
  memory->destroy(g2_a_a_min);
  memory->destroy(g2_a_b_min);
  memory->destroy(g5_a_aa_min);
  memory->destroy(g5_a_ab_min);
  memory->destroy(g5_a_bb_min);
  memory->destroy(g2_b_a_min);
  memory->destroy(g2_b_b_min);
  memory->destroy(g5_b_aa_min);
  memory->destroy(g5_b_ab_min);
  memory->destroy(g5_b_bb_min);
  memory->destroy(g2_a_a);
  memory->destroy(g2_a_b);
  memory->destroy(g5_a_aa);
  memory->destroy(g5_a_ab);
  memory->destroy(g5_a_bb);
  memory->destroy(g2_b_a);
  memory->destroy(g2_b_b);
  memory->destroy(g5_b_aa);
  memory->destroy(g5_b_ab);
  memory->destroy(g5_b_bb);
  memory->destroy(g2_deriv_a_a);
  memory->destroy(g2_deriv_a_b);
  memory->destroy(g5_deriv_a_aa);
  memory->destroy(g5_deriv_a_ab);
  memory->destroy(g5_deriv_a_bb);
  memory->destroy(g2_deriv_b_a);
  memory->destroy(g2_deriv_b_b);
  memory->destroy(g5_deriv_b_aa);
  memory->destroy(g5_deriv_b_ab);
  memory->destroy(g5_deriv_b_bb);
  memory->destroy(hidden_a);
  memory->destroy(hidden_b);
  memory->destroy(input_a);
  memory->destroy(input_b);
  memory->destroy(dGdx_a);
  memory->destroy(dGdy_a);
  memory->destroy(dGdz_a);
  memory->destroy(dGdx_b);
  memory->destroy(dGdy_b);
  memory->destroy(dGdz_b);


  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(neighshort);
    delete [] map;
  }

}

/* ---------------------------------------------------------------------- */

void PairNNPTorch::compute(int eflag, int vflag)
{
  int i,j,k,n,ii,jj,kk,inum,jnum;
  int itype,jtype,ktype;
  tagint itag,jtag;
  double xtmp,ytmp,ztmp,delx,dely,delz,evdwl,fpair;
  double rsq,rsq1,rsq2,srsq1,srsq2;
  double delr1[3],delr2[3],fx,fy,fz;
  int *ilist,*jlist,*numneigh,**firstneigh;

  evdwl = 0.0;
  if (eflag || vflag) ev_setup(eflag,vflag);
  else evflag = vflag_fdotr = vflag_atom = 0;

  double **x = atom->x;
  double **f = atom->f;
  tagint *tag = atom->tag;
  int *type = atom->type;
  int nlocal = atom->nlocal; // # of atoms / core
  int newton_pair = force->newton_pair;
  const double cutshortsq = cutmax*cutmax;

  inum = list->inum; // # of atoms
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;


  int nall = atom->nlocal + atom->nghost;
  memory->create(g2_deriv_a_a,nall,3,g_a[0],"pair:nnp1:g2_deriv_a_a");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_a[0]; j++) {
        g2_deriv_a_a[i][0][j] = 0.0;
        g2_deriv_a_a[i][1][j] = 0.0;
        g2_deriv_a_a[i][2][j] = 0.0;
  }}
  memory->create(g2_deriv_a_b,nall,3,g_a[1],"pair:nnp1:g2_deriv_a_b");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_a[1]; j++) {
        g2_deriv_a_b[i][0][j] = 0.0;
        g2_deriv_a_b[i][1][j] = 0.0;
        g2_deriv_a_b[i][2][j] = 0.0;
  }}
  memory->create(g5_deriv_a_aa,nall,3,g_a[2],"pair:nnp1:g5_deriv_a_aa");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_a[2]; j++) {
        g5_deriv_a_aa[i][0][j] = 0.0;
        g5_deriv_a_aa[i][1][j] = 0.0;
        g5_deriv_a_aa[i][2][j] = 0.0;
  }}
  memory->create(g5_deriv_a_ab,nall,3,g_a[3],"pair:nnp1:g5_deriv_a_ab");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_a[3]; j++) {
        g5_deriv_a_ab[i][0][j] = 0.0;
        g5_deriv_a_ab[i][1][j] = 0.0;
        g5_deriv_a_ab[i][2][j] = 0.0;
  }}
  memory->create(g5_deriv_a_bb,nall,3,g_a[4],"pair:nnp1:g5_deriv_a_bb");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_a[4]; j++) {
        g5_deriv_a_bb[i][0][j] = 0.0;
        g5_deriv_a_bb[i][1][j] = 0.0;
        g5_deriv_a_bb[i][2][j] = 0.0;
  }}

  memory->create(g2_deriv_b_a,nall,3,g_b[0],"pair:nnp1:g2_deriv_b_a");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_b[0]; j++) {
        g2_deriv_b_a[i][0][j] = 0.0;
        g2_deriv_b_a[i][1][j] = 0.0;
        g2_deriv_b_a[i][2][j] = 0.0;
  }}
  memory->create(g2_deriv_b_b,nall,3,g_b[1],"pair:nnp1:g2_deriv_b_b");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_b[1]; j++) {
        g2_deriv_b_b[i][0][j] = 0.0;
        g2_deriv_b_b[i][1][j] = 0.0;
        g2_deriv_b_b[i][2][j] = 0.0;
  }}
  memory->create(g5_deriv_b_aa,nall,3,g_b[2],"pair:nnp1:g5_deriv_b_aa");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_b[2]; j++) {
        g5_deriv_b_aa[i][0][j] = 0.0;
        g5_deriv_b_aa[i][1][j] = 0.0;
        g5_deriv_b_aa[i][2][j] = 0.0;
  }}
  memory->create(g5_deriv_b_ab,nall,3,g_b[3],"pair:nnp1:g5_deriv_b_ab");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_b[3]; j++) {
        g5_deriv_b_ab[i][0][j] = 0.0;
        g5_deriv_b_ab[i][1][j] = 0.0;
        g5_deriv_b_ab[i][2][j] = 0.0;
  }}
  memory->create(g5_deriv_b_bb,nall,3,g_b[4],"pair:nnp1:g5_deriv_b_bb");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_b[4]; j++) {
        g5_deriv_b_bb[i][0][j] = 0.0;
        g5_deriv_b_bb[i][1][j] = 0.0;
        g5_deriv_b_bb[i][2][j] = 0.0;
  }}


  // loop over full neighbor list of my atoms

  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    itype = map[type[i]]; // element
    xtmp = x[i][0]; ytmp = x[i][1]; ztmp = x[i][2];

    // SF : array size(num_g2), SF_deriv : array size(natom,3,num_g2)
    jlist = firstneigh[i];
    jnum = numneigh[i];
    int numshort = 0;

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj];
      j &= NEIGHMASK; //???
      delx = xtmp - x[j][0]; dely = ytmp - x[j][1]; delz = ztmp - x[j][2];
      rsq = delx*delx + dely*dely + delz*delz; // rc**2
      if (rsq < cutshortsq) {
        neighshort[numshort++] = j;
        if (numshort >= maxshort) {
          maxshort += maxshort/2;
          memory->grow(neighshort,maxshort,"pair:neighshort");
        }
      }
    } // for jj

    // three-body interactions, skip immediately if I-J is not within cutoff
    for (jj = 0; jj < numshort; jj++) {
      j = neighshort[jj];
      jtype = map[type[j]];
      delr1[0] = x[j][0] - xtmp; delr1[1] = x[j][1] - ytmp; delr1[2] = x[j][2] - ztmp;
      rsq1 = delr1[0]*delr1[0] + delr1[1]*delr1[1] + delr1[2]*delr1[2];
      if (rsq1 >= cutshortsq) continue;
      srsq1 = sqrt(rsq1);

      // A-
      if (itype == 0) {
        // A-A
        if(jtype == 0) {
          sf_g2(i,j,srsq1,
                x[i][0],x[i][1],x[i][2],
                x[j][0],x[j][1],x[j][2],
                g2_a_a, g2_deriv_a_a, g_a[0],
                eta2_a_a, rs2_a_a);
        }
        // A-B
        else if(jtype == 1) {
          sf_g2(i,j,srsq1,
                x[i][0],x[i][1],x[i][2],
                x[j][0],x[j][1],x[j][2],
                g2_a_b, g2_deriv_a_b, g_a[1],
                eta2_a_b, rs2_a_b);
        }
      } // A-
      // B-
      else if(itype == 1) {
        // B-A
        if(jtype == 0) {
          sf_g2(i,j,srsq1,
                x[i][0],x[i][1],x[i][2],
                x[j][0],x[j][1],x[j][2],
                g2_b_a, g2_deriv_b_a, g_b[0],
                eta2_b_a, rs2_b_a);
        }
        // B-B
        else if(jtype == 1) {
          sf_g2(i,j,srsq1,
                x[i][0],x[i][1],x[i][2],
                x[j][0],x[j][1],x[j][2],
                g2_b_b, g2_deriv_b_b, g_b[1],
                eta2_b_b, rs2_b_b);
        }
      } // B-

      for (kk = 0; kk < numshort; kk++) {
        if (jj == kk) continue;
        k = neighshort[kk];
        ktype = map[type[k]];
        delr2[0] = x[k][0] - xtmp; delr2[1] = x[k][1] - ytmp; delr2[2] = x[k][2] - ztmp;
        rsq2 = delr2[0]*delr2[0] + delr2[1]*delr2[1] + delr2[2]*delr2[2];
        if (rsq2 >= cutshortsq) continue;
        srsq2 = sqrt(rsq2);

        // A-
        if (itype == 0) {
          // A-AA
          if (jtype == 0 && ktype == 0) {
            sf_g5(i,j,k,srsq1,srsq2,
                  x[i][0],x[i][1],x[i][2],
                  x[j][0],x[j][1],x[j][2],
                  x[k][0],x[k][1],x[k][2],
                  g5_a_aa,g5_deriv_a_aa,g_a[2],
                  eta5_a_aa,lambda5_a_aa,zeta5_a_aa);
          }
          // A-AB
          else if (jtype == 0 && ktype == 1) {
            sf_g5(i,j,k,srsq1,srsq2,
                  x[i][0],x[i][1],x[i][2],
                  x[j][0],x[j][1],x[j][2],
                  x[k][0],x[k][1],x[k][2],
                  g5_a_ab,g5_deriv_a_ab,g_a[3],
                  eta5_a_ab,lambda5_a_ab,zeta5_a_ab);
          }
          // A-BB
          else if (jtype == 1 && ktype == 1) {
            sf_g5(i,j,k,srsq1,srsq2,
                  x[i][0],x[i][1],x[i][2],
                  x[j][0],x[j][1],x[j][2],
                  x[k][0],x[k][1],x[k][2],
                  g5_a_bb,g5_deriv_a_bb,g_a[4],
                  eta5_a_bb,lambda5_a_bb,zeta5_a_bb);
          }
          // A-BA,-CA,-CB
          else continue;
        } // A-
        // B-
        else if(itype == 1) {
          // B-AA
          if (jtype == 0 && ktype == 0) {
            sf_g5(i,j,k,srsq1,srsq2,
                  x[i][0],x[i][1],x[i][2],
                  x[j][0],x[j][1],x[j][2],
                  x[k][0],x[k][1],x[k][2],
                  g5_b_aa,g5_deriv_b_aa,g_b[2],
                  eta5_b_aa,lambda5_b_aa,zeta5_b_aa);
          }
          // B-AB
          else if (jtype == 0 && ktype == 1) {
            sf_g5(i,j,k,srsq1,srsq2,
                  x[i][0],x[i][1],x[i][2],
                  x[j][0],x[j][1],x[j][2],
                  x[k][0],x[k][1],x[k][2],
                  g5_b_ab,g5_deriv_b_ab,g_b[3],
                  eta5_b_ab,lambda5_b_ab,zeta5_b_ab);
          }
          // B-BB
          else if (jtype == 1 && ktype == 1) {
            sf_g5(i,j,k,srsq1,srsq2,
                  x[i][0],x[i][1],x[i][2],
                  x[j][0],x[j][1],x[j][2],
                  x[k][0],x[k][1],x[k][2],
                  g5_b_bb,g5_deriv_b_bb,g_b[4],
                  eta5_b_bb,lambda5_b_bb,zeta5_b_bb);
          }
          else continue;
        }

      } // for kk
    } // for jj

    // --- PyTorch NNP Forward and Backward ---
    torch::Tensor x_a_cpu, x_b_cpu;
    auto device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;

    int total_a = g_a[0] + g_a[1] + g_a[2] + g_a[3] + g_a[4];
    int total_b = g_b[0] + g_b[1] + g_b[2] + g_b[3] + g_b[4];

    if (itype == 0) {
      x_a_cpu = torch::zeros({1, total_a}, torch::dtype(torch::kFloat32).device(torch::kCPU));
      x_b_cpu = torch::zeros({1, total_b}, torch::dtype(torch::kFloat32).device(torch::kCPU)); // Dummy B input

      float* x_ptr = x_a_cpu.data_ptr<float>();
      int idx = 0;
      for (int k=0; k<g_a[0]; k++) x_ptr[idx++] = g2_a_a[k];
      for (int k=0; k<g_a[1]; k++) x_ptr[idx++] = g2_a_b[k];
      for (int k=0; k<g_a[2]; k++) x_ptr[idx++] = g5_a_aa[k];
      for (int k=0; k<g_a[3]; k++) x_ptr[idx++] = g5_a_ab[k];
      for (int k=0; k<g_a[4]; k++) x_ptr[idx++] = g5_a_bb[k];

    } else if (itype == 1) {
      x_a_cpu = torch::zeros({1, total_a}, torch::dtype(torch::kFloat32).device(torch::kCPU)); // Dummy A input
      x_b_cpu = torch::zeros({1, total_b}, torch::dtype(torch::kFloat32).device(torch::kCPU));

      float* x_ptr = x_b_cpu.data_ptr<float>();
      int idx = 0;
      for (int k=0; k<g_b[0]; k++) x_ptr[idx++] = g2_b_a[k];
      for (int k=0; k<g_b[1]; k++) x_ptr[idx++] = g2_b_b[k];
      for (int k=0; k<g_b[2]; k++) x_ptr[idx++] = g5_b_aa[k];
      for (int k=0; k<g_b[3]; k++) x_ptr[idx++] = g5_b_ab[k];
      for (int k=0; k<g_b[4]; k++) x_ptr[idx++] = g5_b_bb[k];
    }

    // Move to device and require gradients
    torch::Tensor x_a = x_a_cpu.to(device);
    torch::Tensor x_b = x_b_cpu.to(device);
    if (itype == 0) x_a.requires_grad_(true);
    else x_b.requires_grad_(true);

    // Forward pass
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(x_a);
    inputs.push_back(x_b);

    auto output_tuple = model->forward(inputs).toTuple();
    torch::Tensor out_a = output_tuple->elements()[0].toTensor();
    torch::Tensor out_b = output_tuple->elements()[1].toTensor();

    torch::Tensor out_energy;
    if (itype == 0) out_energy = out_a[0][0];
    else out_energy = out_b[0][0];

    evdwl = out_energy.item<float>();
    if (evflag) ev_tally_full(i,2.0*evdwl,0.0,0.0,0.0,0.0,0.0);

    // Backward pass to get dE/dG
    out_energy.backward();

    torch::Tensor grad_cpu;
    if (itype == 0) grad_cpu = x_a.grad().cpu();
    else grad_cpu = x_b.grad().cpu();
    float* grad_ptr = grad_cpu.data_ptr<float>();

    // Chain rule for Force i
    fx = fy = fz = 0.0;
    if (itype == 0) {
      int idx = 0;
      for (int k=0; k<g_a[0]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_a_a[k][i][0]; fy += dE * g2_deriv_a_a[k][i][1]; fz += dE * g2_deriv_a_a[k][i][2]; }
      for (int k=0; k<g_a[1]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_a_b[k][i][0]; fy += dE * g2_deriv_a_b[k][i][1]; fz += dE * g2_deriv_a_b[k][i][2]; }
      for (int k=0; k<g_a[2]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_a_aa[k][i][0]; fy += dE * g5_deriv_a_aa[k][i][1]; fz += dE * g5_deriv_a_aa[k][i][2]; }
      for (int k=0; k<g_a[3]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_a_ab[k][i][0]; fy += dE * g5_deriv_a_ab[k][i][1]; fz += dE * g5_deriv_a_ab[k][i][2]; }
      for (int k=0; k<g_a[4]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_a_bb[k][i][0]; fy += dE * g5_deriv_a_bb[k][i][1]; fz += dE * g5_deriv_a_bb[k][i][2]; }
    } else {
      int idx = 0;
      for (int k=0; k<g_b[0]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_b_a[k][i][0]; fy += dE * g2_deriv_b_a[k][i][1]; fz += dE * g2_deriv_b_a[k][i][2]; }
      for (int k=0; k<g_b[1]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_b_b[k][i][0]; fy += dE * g2_deriv_b_b[k][i][1]; fz += dE * g2_deriv_b_b[k][i][2]; }
      for (int k=0; k<g_b[2]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_b_aa[k][i][0]; fy += dE * g5_deriv_b_aa[k][i][1]; fz += dE * g5_deriv_b_aa[k][i][2]; }
      for (int k=0; k<g_b[3]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_b_ab[k][i][0]; fy += dE * g5_deriv_b_ab[k][i][1]; fz += dE * g5_deriv_b_ab[k][i][2]; }
      for (int k=0; k<g_b[4]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_b_bb[k][i][0]; fy += dE * g5_deriv_b_bb[k][i][1]; fz += dE * g5_deriv_b_bb[k][i][2]; }
    }
    f[i][0] += fx; f[i][1] += fy; f[i][2] += fz;

    // Chain rule for Force j
    for (jj = 0; jj < numshort; jj++) {
      j = neighshort[jj];
      jtype = map[type[j]];
      fx = fy = fz = 0.0;
      if (itype == 0) {
        int idx = 0;
        for (int k=0; k<g_a[0]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_a_a[k][j][0]; fy += dE * g2_deriv_a_a[k][j][1]; fz += dE * g2_deriv_a_a[k][j][2]; }
        for (int k=0; k<g_a[1]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_a_b[k][j][0]; fy += dE * g2_deriv_a_b[k][j][1]; fz += dE * g2_deriv_a_b[k][j][2]; }
        for (int k=0; k<g_a[2]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_a_aa[k][j][0]; fy += dE * g5_deriv_a_aa[k][j][1]; fz += dE * g5_deriv_a_aa[k][j][2]; }
        for (int k=0; k<g_a[3]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_a_ab[k][j][0]; fy += dE * g5_deriv_a_ab[k][j][1]; fz += dE * g5_deriv_a_ab[k][j][2]; }
        for (int k=0; k<g_a[4]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_a_bb[k][j][0]; fy += dE * g5_deriv_a_bb[k][j][1]; fz += dE * g5_deriv_a_bb[k][j][2]; }
      } else {
        int idx = 0;
        for (int k=0; k<g_b[0]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_b_a[k][j][0]; fy += dE * g2_deriv_b_a[k][j][1]; fz += dE * g2_deriv_b_a[k][j][2]; }
        for (int k=0; k<g_b[1]; k++) { double dE = grad_ptr[idx++]; fx += dE * g2_deriv_b_b[k][j][0]; fy += dE * g2_deriv_b_b[k][j][1]; fz += dE * g2_deriv_b_b[k][j][2]; }
        for (int k=0; k<g_b[2]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_b_aa[k][j][0]; fy += dE * g5_deriv_b_aa[k][j][1]; fz += dE * g5_deriv_b_aa[k][j][2]; }
        for (int k=0; k<g_b[3]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_b_ab[k][j][0]; fy += dE * g5_deriv_b_ab[k][j][1]; fz += dE * g5_deriv_b_ab[k][j][2]; }
        for (int k=0; k<g_b[4]; k++) { double dE = grad_ptr[idx++]; fx += dE * g5_deriv_b_bb[k][j][0]; fy += dE * g5_deriv_b_bb[k][j][1]; fz += dE * g5_deriv_b_bb[k][j][2]; }
      }
      f[j][0] += fx; f[j][1] += fy; f[j][2] += fz;

      if (vflag_either || eflag_atom) {
        double delx = x[i][0] - x[j][0];
        double dely = x[i][1] - x[j][1];
        double delz = x[i][2] - x[j][2];
        if (vflag_either) ev_tally_xyz(i,j,nlocal,newton_pair,0.0,0.0,-fx,-fy,-fz,delx,dely,delz);
      }
    } // jj2

    // initializaiton
    for (i = 0; i < nall; i++) {
    for (j = 0; j < 3; j++) {
      for (k = 0; k < g_a[0]; k++) g2_deriv_a_a[i][j][k] = 0.0;
      for (k = 0; k < g_a[1]; k++) g2_deriv_a_b[i][j][k] = 0.0;
      for (k = 0; k < g_a[2]; k++) g5_deriv_a_aa[i][j][k] = 0.0;
      for (k = 0; k < g_a[3]; k++) g5_deriv_a_ab[i][j][k] = 0.0;
      for (k = 0; k < g_a[4]; k++) g5_deriv_a_bb[i][j][k] = 0.0;
      for (k = 0; k < g_b[0]; k++) g2_deriv_b_a[i][j][k] = 0.0;
      for (k = 0; k < g_b[1]; k++) g2_deriv_b_b[i][j][k] = 0.0;
      for (k = 0; k < g_b[2]; k++) g5_deriv_b_aa[i][j][k] = 0.0;
      for (k = 0; k < g_b[3]; k++) g5_deriv_b_ab[i][j][k] = 0.0;
      for (k = 0; k < g_b[4]; k++) g5_deriv_b_bb[i][j][k] = 0.0;
    }}

  } // for ii


  if (vflag_fdotr) virial_fdotr_compute();


  memory->destroy(g2_deriv_a_a);
  memory->destroy(g2_deriv_a_b);
  memory->destroy(g5_deriv_a_aa);
  memory->destroy(g5_deriv_a_ab);
  memory->destroy(g5_deriv_a_bb);
  memory->destroy(g2_deriv_b_a);
  memory->destroy(g2_deriv_b_b);
  memory->destroy(g5_deriv_b_aa);
  memory->destroy(g5_deriv_b_ab);
  memory->destroy(g5_deriv_b_bb);


}

/* ---------------------------------------------------------------------- */

void PairNNPTorch::allocate()
{

  allocated = 1;
  int n = atom->ntypes;
  memory->create(setflag,n+1,n+1,"pair:setflag");
  memory->create(cutsq,n+1,n+1,"pair:cutsq");
  memory->create(neighshort,maxshort,"pair:neighshort");
  map = new int[n+1];

}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

void PairNNPTorch::settings(int narg, char **/*arg*/)
{

  if (narg != 0) error->all(FLERR,"Illegal pair_style command");

}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

void PairNNPTorch::coeff(int narg, char **arg)
{

  int i,j,n;

  if (!allocated) allocate();

  if (narg != 4 + atom->ntypes)
    error->all(FLERR,"Incorrect args for pair coefficients. Usage: pair_coeff * * nnp_torch <param_file.nnp> <model_file.pt> <elements...>");

  // insure I,J args are * *

  if (strcmp(arg[0],"*") != 0 || strcmp(arg[1],"*") != 0)
    error->all(FLERR,"Incorrect args for pair coefficients");

  // read args that map atom types to elements in potential file
  // map[i] = which element the Ith atom type is, -1 if NULL
  // nelements = # of unique elements
  // elements = list of element names

  if (elements) {
    for (i = 0; i < nelements; i++) delete [] elements[i];
    delete [] elements;
  }
  elements = new char*[atom->ntypes];
  for (i = 0; i < atom->ntypes; i++) elements[i] = NULL;

  nelements = 0;
  for (i = 4; i < narg; i++) {
    if (strcmp(arg[i],"NULL") == 0) {
      map[i-3] = -1;
      continue;
    }
    for (j = 0; j < nelements; j++)
      if (strcmp(arg[i],elements[j]) == 0) break;
    map[i-3] = j;
    if (j == nelements) {
      n = strlen(arg[i]) + 1;
      elements[j] = new char[n];
      strcpy(elements[j],arg[i]);
      nelements++;
    }
  }

  // read potential file and initialize potential parameters

  read_file(arg[2]);
  setup_params();

  // Load PyTorch model
  pt_model_file = new char[strlen(arg[3]) + 1];
  strcpy(pt_model_file, arg[3]);

  try {
    model = new torch::jit::Module(torch::jit::load(pt_model_file));
    if (torch::cuda::is_available()) {
      model->to(torch::kCUDA);
      if (comm->me == 0) {
        if (screen) fprintf(screen, "PairNNPTorch loaded PyTorch model onto CUDA: %s\n", pt_model_file);
      }
    } else {
      if (comm->me == 0) {
        if (screen) fprintf(screen, "PairNNPTorch warning: CUDA not available. Loaded onto CPU: %s\n", pt_model_file);
      }
    }
  } catch (const c10::Error& e) {
    if (comm->me == 0) std::cerr << "error loading the model:\n" << e.what() << std::endl;
    error->all(FLERR, "Failed to load PyTorch NNP model");
  } catch (const std::exception& e) {
    if (comm->me == 0) std::cerr << "std::exception loading the model:\n" << e.what() << std::endl;
    error->all(FLERR, "Failed to load PyTorch NNP model");
  }

  // clear setflag since coeff() called once with I,J = * *

  n = atom->ntypes;
  for (i = 1; i <= n; i++)
    for (j = i; j <= n; j++)
      setflag[i][j] = 0;

  // set setflag i,j for type pairs where both are mapped to elements

  int count = 0;
  for (i = 1; i <= n; i++)
    for (j = i; j <= n; j++)
      if (map[i] >= 0 && map[j] >= 0) {
        setflag[i][j] = 1;
        count++;
      }

  if (count == 0) error->all(FLERR,"Incorrect args for pair coefficients");

}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairNNPTorch::init_style()
{

  if (atom->tag_enable == 0)
    error->all(FLERR,"Pair style NNP requires atom IDs");
  if (force->newton_pair == 0)
    error->all(FLERR,"Pair style NNP requires newton pair on");

  // need a full neighbor list

  int irequest = neighbor->request(this,instance_me);
  // LAMMPS 2023+ uses a different API for requests
  // They usually default to half, but if we need full:
  // neighbor->requests[irequest]->request_full();

  arraynnp();

}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairNNPTorch::init_one(int i, int j)
{

  if (setflag[i][j] == 0) error->all(FLERR,"All pair coeffs are not set");


  return cutmax;

}

/* ---------------------------------------------------------------------- */

void PairNNPTorch::read_file(char *file)
{
  //Read file decleared in pair_coeff tag

  memory->sfree(params);
  params = NULL;
  nparams = maxparam = 0;

  // open file on proc 0

  FILE *fp;
  if (comm->me == 0) {
    fp = utils::open_potential(file, lmp, nullptr);
    if (fp == NULL) {
      char str[128];
      snprintf(str,128,"Cannot open NNP potential file %s",file);
      error->one(FLERR,str);
    }
  }

  // Find weight parameters from file
  //rewind(fp);
  char sen[MAXLINE],*mojiretsu;
  int ns,nsuji,dummyi;
  int end_of_file = 0;
  int end_of_weight_a = 0;
  int end_of_weight_b = 0;

  while (1) {
    if (comm->me == 0) {
      mojiretsu = fgets(sen,MAXLINE,fp);
      if(mojiretsu == NULL) {
        end_of_file = 1;
        fclose(fp);
      } else ns = strlen(sen) + 1;
    }
    MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
    if (end_of_file) break;
    MPI_Bcast(&ns,1,MPI_INT,0,world);
    MPI_Bcast(sen,ns,MPI_CHAR,0,world);

    if ((mojiretsu = strchr(sen,'#'))) *mojiretsu = '\0';
    nsuji = utils::count_words(sen);
    // nwords = # of words per line
    if (nsuji == 0) continue;

    //char sen2[MAXLINE],*moji;
    //int nlayer_a,dummyi;
    //int end_of_file = 0;
    //int end_of_weight = 0;

    mojiretsu = strtok(sen," \t\n\r\f");
    while (mojiretsu) {
      if (strcmp(mojiretsu,"cutoff_distance") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if(mojiretsu == NULL) return;
        rc = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        dummyi = atof(mojiretsu);
        g_a = new int[ dummyi ];
      }
      else if (strcmp(mojiretsu,"num_g2_a_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_a[0] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g2_a_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_a[1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g5_a_aa") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_a[2] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g5_a_ab") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_a[3] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g5_a_bb") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_a[4] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        dummyi = atof(mojiretsu);
        g_b = new int[ dummyi ];
      }
      else if (strcmp(mojiretsu,"num_g2_b_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_b[0] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g2_b_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_b[1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g5_b_aa") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_b[2] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g5_b_ab") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_b[3] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"num_g5_b_bb") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_b[4] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"nlayer_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        nlayer_a = atof(mojiretsu);
        layer_a = new int[nlayer_a];
        layer_a[0] =   g_a[0]  + g_a[1]
                     + g_a[2]  + g_a[3]
                     + g_a[4];
      }
      else if (strcmp(mojiretsu,"node_h1_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        layer_a[1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"node_h2_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        layer_a[2] = atof(mojiretsu);
      } // node_h3_a, node_h4_a, need to revise!!
      else if (strcmp(mojiretsu,"node_out_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        layer_a[nlayer_a-1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"nlayer_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        nlayer_b = atof(mojiretsu);
        layer_b = new int[nlayer_b];
        layer_b[0] =   g_b[0] + g_b[1]
                     + g_b[2] + g_b[3]
                     + g_b[4];
      }
      else if (strcmp(mojiretsu,"node_h1_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        layer_b[1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"node_h2_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        layer_b[2] = atof(mojiretsu);
      } // node_h3_a, node_h4_a, need to revise!!
      else if (strcmp(mojiretsu,"node_out_b") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        layer_b[nlayer_b-1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"param_g2_a_a") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2*g_a[0]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2*g_a[0]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta2_a_a = new double[ g_a[0] ];
        rs2_a_a  = new double[ g_a[0] ];
        for (int i=0; i<g_a[0]; i++) {
          eta2_a_a[i] = atof( suji[2*i] );
          rs2_a_a[i] = atof( suji[2*i+1] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g2_a_b") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2*g_a[1]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2*g_a[1]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta2_a_b = new double[ g_a[1] ];
        rs2_a_b  = new double[ g_a[1] ];
        for (int i=0; i<g_a[1]; i++) {
          eta2_a_b[i] = atof( suji[2*i] );
          rs2_a_b[i] = atof( suji[2*i+1] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g5_a_aa") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_a[2]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 4*g_a[2]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_a_aa    = new double[ g_a[2] ];
        theta5_a_aa  = new double[ g_a[2] ];
        zeta5_a_aa   = new double[ g_a[2] ];
        lambda5_a_aa = new double[ g_a[2] ];
        for (int i=0; i<g_a[2]; i++) {
          eta5_a_aa[i]    = atof( suji[4*i] );
          theta5_a_aa[i]  = atof( suji[4*i+1] );
          zeta5_a_aa[i]   = atof( suji[4*i+2] );
          lambda5_a_aa[i] = atof( suji[4*i+3] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g5_a_ab") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_a[3]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 4*g_a[3]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_a_ab    = new double[ g_a[3] ];
        theta5_a_ab  = new double[ g_a[3] ];
        zeta5_a_ab   = new double[ g_a[3] ];
        lambda5_a_ab = new double[ g_a[3] ];
        for (int i=0; i<g_a[3]; i++) {
          eta5_a_ab[i]    = atof( suji[4*i] );
          theta5_a_ab[i]  = atof( suji[4*i+1] );
          zeta5_a_ab[i]   = atof( suji[4*i+2] );
          lambda5_a_ab[i] = atof( suji[4*i+3] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g5_a_bb") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_a[4]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 4*g_a[4]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_a_bb    = new double[ g_a[4] ];
        theta5_a_bb  = new double[ g_a[4] ];
        zeta5_a_bb   = new double[ g_a[4] ];
        lambda5_a_bb = new double[ g_a[4] ];
        for (int i=0; i<g_a[4]; i++) {
          eta5_a_bb[i]    = atof( suji[4*i] );
          theta5_a_bb[i]  = atof( suji[4*i+1] );
          zeta5_a_bb[i]   = atof( suji[4*i+2] );
          lambda5_a_bb[i] = atof( suji[4*i+3] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g2_b_a") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2*g_b[0]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2*g_b[0]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta2_b_a = new double[ g_b[0] ];
        rs2_b_a  = new double[ g_b[0] ];
        for (int i=0; i<g_b[0]; i++) {
          eta2_b_a[i] = atof( suji[2*i] );
          rs2_b_a[i] = atof( suji[2*i+1] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g2_b_b") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2*g_b[1]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2*g_b[1]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta2_b_b = new double[ g_b[1] ];
        rs2_b_b  = new double[ g_b[1] ];
        for (int i=0; i<g_b[1]; i++) {
          eta2_b_b[i] = atof( suji[2*i] );
          rs2_b_b[i] = atof( suji[2*i+1] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g5_b_aa") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_b[2]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 4*g_b[2]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_b_aa    = new double[ g_b[2] ];
        theta5_b_aa  = new double[ g_b[2] ];
        zeta5_b_aa   = new double[ g_b[2] ];
        lambda5_b_aa = new double[ g_b[2] ];
        for (int i=0; i<g_b[2]; i++) {
          eta5_b_aa[i]    = atof( suji[4*i] );
          theta5_b_aa[i]  = atof( suji[4*i+1] );
          zeta5_b_aa[i]   = atof( suji[4*i+2] );
          lambda5_b_aa[i] = atof( suji[4*i+3] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g5_b_ab") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_b[3]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 4*g_b[3]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_b_ab    = new double[ g_b[3] ];
        theta5_b_ab  = new double[ g_b[3] ];
        zeta5_b_ab   = new double[ g_b[3] ];
        lambda5_b_ab = new double[ g_b[3] ];
        for (int i=0; i<g_b[3]; i++) {
          eta5_b_ab[i]    = atof( suji[4*i] );
          theta5_b_ab[i]  = atof( suji[4*i+1] );
          zeta5_b_ab[i]   = atof( suji[4*i+2] );
          lambda5_b_ab[i] = atof( suji[4*i+3] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"param_g5_b_bb") == 0) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_b[4]) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 4*g_b[4]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_b_bb    = new double[ g_b[4] ];
        theta5_b_bb  = new double[ g_b[4] ];
        zeta5_b_bb   = new double[ g_b[4] ];
        lambda5_b_bb = new double[ g_b[4] ];
        for (int i=0; i<g_b[4]; i++) {
          eta5_b_bb[i]    = atof( suji[4*i] );
          theta5_b_bb[i]  = atof( suji[4*i+1] );
          zeta5_b_bb[i]   = atof( suji[4*i+2] );
          lambda5_b_bb[i] = atof( suji[4*i+3] );
        }
        delete [] suji,sen2,moji;
      }
      else if (strcmp(mojiretsu,"g2_a_a_max") == 0) {
        g2_a_a_max = new double[ g_a[0] ];
        for (int i = 0; i < g_a[0]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_a_a_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_a_a_min") == 0) {
        g2_a_a_min = new double[ g_a[0] ];
        for (int i = 0; i < g_a[0]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_a_a_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_a_b_max") == 0) {
        g2_a_b_max = new double[ g_a[1] ];
        for (int i = 0; i < g_a[1]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_a_b_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_a_b_min") == 0) {
        g2_a_b_min = new double[ g_a[1] ];
        for (int i = 0; i < g_a[1]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_a_b_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_aa_max") == 0) {
        g5_a_aa_max = new double[ g_a[2] ];
        for (int i = 0; i < g_a[2]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_aa_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_aa_min") == 0) {
        g5_a_aa_min = new double[ g_a[2] ];
        for (int i = 0; i < g_a[2]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_aa_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_ab_max") == 0) {
        g5_a_ab_max = new double[ g_a[3] ];
        for (int i = 0; i < g_a[3]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_ab_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_ab_min") == 0) {
        g5_a_ab_min = new double[ g_a[3] ];
        for (int i = 0; i < g_a[3]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_ab_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_bb_max") == 0) {
        g5_a_bb_max = new double[ g_a[4] ];
        for (int i = 0; i < g_a[4]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_bb_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_bb_min") == 0) {
        g5_a_bb_min = new double[ g_a[4] ];
        for (int i = 0; i < g_a[4]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_bb_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_b_a_max") == 0) {
        g2_b_a_max = new double[ g_b[0] ];
        for (int i = 0; i < g_b[0]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_b_a_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_b_a_min") == 0) {
        g2_b_a_min = new double[ g_b[0] ];
        for (int i = 0; i < g_b[0]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_b_a_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_b_b_max") == 0) {
        g2_b_b_max = new double[ g_b[1] ];
        for (int i = 0; i < g_b[1]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_b_b_max[dummyi] = atof( suji[1] );
//printf("\n g2_b_b_max %15.9f",g2_b_b_max[dummyi]);
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g2_b_b_min") == 0) {
        g2_b_b_min = new double[ g_b[1] ];
        for (int i = 0; i < g_b[1]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_b_b_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_b_aa_max") == 0) {
        g5_b_aa_max = new double[ g_b[2] ];
        for (int i = 0; i < g_b[2]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_b_aa_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_b_aa_min") == 0) {
        g5_b_aa_min = new double[ g_b[2] ];
        for (int i = 0; i < g_b[2]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_b_aa_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_b_ab_max") == 0) {
        g5_b_ab_max = new double[ g_b[3] ];
        for (int i = 0; i < g_b[3]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_b_ab_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_b_ab_min") == 0) {
        g5_b_ab_min = new double[ g_b[3] ];
        for (int i = 0; i < g_b[3]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_b_ab_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_b_bb_max") == 0) {
        g5_b_bb_max = new double[ g_b[4] ];
        for (int i = 0; i < g_b[4]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_b_bb_max[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_b_bb_min") == 0) {
        g5_b_bb_min = new double[ g_b[4] ];
        for (int i = 0; i < g_b[4]; i++) {
        char sen2[MAXLINE],*moji;
        if (comm->me == 0) {
          moji = fgets(sen2,MAXLINE,fp);
          if (moji == NULL) {
            end_of_file = 1;
            fclose(fp);
          } else ns = strlen(sen2) + 1;
        }
        MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
        if (end_of_file) break;
        MPI_Bcast(&ns,1,MPI_INT,0,world);
        MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
        if ((moji = strchr(sen2,'#'))) *moji = '\0';
        nsuji = utils::count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 2) {
          ns = strlen(sen2);
          if (comm->me == 0) {
            moji = fgets(&sen2[ns],MAXLINE-ns,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_b_bb_min[dummyi] = atof( suji[1] );
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"weight_a_params") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        nweight_a = atof(mojiretsu);
        weight_a = new double[ nweight_a ];
      }
      else if (strcmp(mojiretsu,"weight_a") == 0) {
        for (int i = 0; i < nweight_a; i++) {
          char sen2[MAXLINE],*moji;
          if (comm->me == 0) {
            moji = fgets(sen2,MAXLINE,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
          if (nsuji == 0) continue;
          while (nsuji < 2) {
            ns = strlen(sen2);
            if (comm->me == 0) {
              moji = fgets(&sen2[ns],MAXLINE-ns,fp);
              if (moji == NULL) {
                end_of_file = 1;
                fclose(fp);
              } else ns = strlen(sen2) + 1;
            }
            MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
            if (end_of_file) break;
            MPI_Bcast(&ns,1,MPI_INT,0,world);
            MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
            if ((moji = strchr(sen2,'#'))) *moji = '\0';
            nsuji = utils::count_words(sen2);
          }
          char **suji = new char*[ 2+1 ];
          nsuji = 0;
          suji[nsuji++] = strtok(sen2," \t\n\r\f");
          while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          weight_a[dummyi] = atof( suji[1] );
          delete [] suji,sen2,moji;
          if (dummyi == nweight_a) {
            end_of_weight_a = 1;
            if (end_of_weight_a) break;
          } // for i
        }
      }
      else if (strcmp(mojiretsu,"weight_b_params") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        nweight_b = atof(mojiretsu);
        weight_b = new double[ nweight_b ];
      }
      else if (strcmp(mojiretsu,"weight_b") == 0) {
        for (int i = 0; i < nweight_b; i++) {
          char sen2[MAXLINE],*moji;
          if (comm->me == 0) {
            moji = fgets(sen2,MAXLINE,fp);
            if (moji == NULL) {
              end_of_file = 1;
              fclose(fp);
            } else ns = strlen(sen2) + 1;
          }
          MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
          if (end_of_file) break;
          MPI_Bcast(&ns,1,MPI_INT,0,world);
          MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
          if ((moji = strchr(sen2,'#'))) *moji = '\0';
          nsuji = utils::count_words(sen2);
          if (nsuji == 0) continue;
          while (nsuji < 2) {
            ns = strlen(sen2);
            if (comm->me == 0) {
              moji = fgets(&sen2[ns],MAXLINE-ns,fp);
              if (moji == NULL) {
                end_of_file = 1;
                fclose(fp);
              } else ns = strlen(sen2) + 1;
            }
            MPI_Bcast(&end_of_file,1,MPI_INT,0,world);
            if (end_of_file) break;
            MPI_Bcast(&ns,1,MPI_INT,0,world);
            MPI_Bcast(sen2,ns,MPI_CHAR,0,world);
            if ((moji = strchr(sen2,'#'))) *moji = '\0';
            nsuji = utils::count_words(sen2);
          }
          char **suji = new char*[ 2+1 ];
          nsuji = 0;
          suji[nsuji++] = strtok(sen2," \t\n\r\f");
          while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          weight_b[dummyi] = atof( suji[1] );
          delete [] suji,sen2,moji;
          if (dummyi == nweight_b) {
            end_of_weight_b = 1;
            if (end_of_weight_b) break;
          } // for i
        }
      }
      mojiretsu = strtok(NULL," \t\n\r\f");
    } // while (mojiretsu)
    if(end_of_weight_b) break;
  } // while (1)


  // count nhidden
  nhidden_a = 0;
  for (int i = 1; i < nlayer_a-1; i++) {
    nhidden_a += layer_a[i] + 1;
  }
  nhidden_b = 0;
  for (int i = 1; i < nlayer_b-1; i++) {
    nhidden_b += layer_b[i] + 1;
  }

}

/* ---------------------------------------------------------------------- */

void PairNNPTorch::setup_params()
{

  int i,j,k,m,n;

  // cutoff distance
  cutmax = rc;

}

/* ---------------------------------------------------------------------- */
void PairNNPTorch::sf_g2(int i, int j, double rij,
                      double x1, double y1, double z1,
                      double x2, double y2, double z2,
                      double *(&g2), double ***(&g2_deriv), int num_g2,
                      double *(&eta2), double *(&rs2) )
{
  double g2_const_1,g2_const_2,g2_const_x,g2_const_y,g2_const_z,g2_const_d;
  double fc1,fc2,sin1,inv_rij;

  fc1 = fc(rij);
  fc2 = 2.0 * fc1;
  inv_rij = 1.0 / rij;
  sin1 = 0.50 * (MY_PI/rc) * sin( (MY_PI*rij/rc) );

  for (int ig2 = 0; ig2 < num_g2; ig2++) {

    g2_const_1 = exp( -eta2[ig2] * pow(rij - rs2[ig2], 2.0) );
    g2[ig2] += g2_const_1 * fc1;
    //g2[ig2] += g2_const_1 * fc(rij);

    g2_const_d = -( eta2[ig2] * (rij - rs2[ig2]) * fc2 ) - sin1;
    //g2_const_d = - ( 2.0 * eta2[ig2] * (rij - rs2[ig2]) * fc(rij) )
    //             - ( 0.50 * (MY_PI/rc) * sin( (MY_PI*rij/rc) ) );

    g2_const_2 = g2_const_d * g2_const_1 * inv_rij;
    //g2_const_2 = g2_const_d * g2_const_1 / rij;

    g2_const_x = g2_const_2 * (x1 - x2);
    g2_const_y = g2_const_2 * (y1 - y2);
    g2_const_z = g2_const_2 * (z1 - z2);

//  (i,i)
    g2_deriv[i][0][ig2] += g2_const_x; //g2_const_1 * ((x1 - x2)/rij) * g2_const_d;
    g2_deriv[i][1][ig2] += g2_const_y; //g2_const_1 * ((y1 - y2)/rij) * g2_const_d;
    g2_deriv[i][2][ig2] += g2_const_z; //g2_const_1 * ((z1 - z2)/rij) * g2_const_d;

//  (i,j)
    g2_deriv[j][0][ig2] -= g2_const_x; //g2_const_1 * ((x1 - x2)/rij) * g2_const_d;
    g2_deriv[j][1][ig2] -= g2_const_y; //g2_const_1 * ((y1 - y2)/rij) * g2_const_d;
    g2_deriv[j][2][ig2] -= g2_const_z; //2_const_1 * ((z1 - z2)/rij) * g2_const_d;

  } // for ig2


}

/* ---------------------------------------------------------------------- */

double PairNNPTorch::fc(double rij)
{
  return 0.5 * ( cos( ( MY_PI * rij )/rc ) + 1.0 );
}

/* ---------------------------------------------------------------------- */

double PairNNPTorch::fc_deriv(double rij, double xi, double xj)
{
  return -( 0.5 * MY_PI * ( xi - xj ) * sin( ( MY_PI * rij )/rc ) )
          /( rc * rij );
}

/* ---------------------------------------------------------------------- */

void PairNNPTorch::sf_g5(int i, int j, int k, double rij, double rik,
                     double x1, double y1, double z1,
                     double x2, double y2, double z2,
                     double x3, double y3, double z3,
                     double *(&g5), double ***(&g5_deriv), int num_g5,
                     double *(&eta5), double *(&lambda5), double *(&zeta5) )
{
  double rij_v[3], rik_v[3];
  double theta_ijk;
  double theta_ijk_dx,theta_ijk_dy,theta_ijk_dz;
  double theta_ijk_dx1,theta_ijk_dy1,theta_ijk_dz1;
  double theta_ijk_dx2,theta_ijk_dy2,theta_ijk_dz2;
  double g5_const_x,g5_const_y,g5_const_z;
  double fc_ij_ik,exp_ij_ik;
  double g5_const_1, g5_const_2;
  double rij_rik,rijrik,inv_rijrik,rij_p2,rik_p2,rij_p3,rik_p3,rikrij_p3,rijrik_p3,inv_rijrik_p3,inv_rikrij_p3;
  double theta_const_1,theta_const_2;
  double g5_const_3,g5_const_4,g5_const_5,g5_const_6,g5_const_7,g5_const_8;
  double g5_const_x0,g5_const_y0,g5_const_z0;
  double g5_const_x1,g5_const_y1,g5_const_z1;
  double g5_const_x2,g5_const_y2,g5_const_z2;
  double fc1,fc2,fc_dx12,fc_dy12,fc_dz12,fc_dx13,fc_dy13,fc_dz13;

  rij_v[0] = x2 - x1;
  rij_v[1] = y2 - y1;
  rij_v[2] = z2 - z1;

  rik_v[0] = x3 - x1;
  rik_v[1] = y3 - y1;
  rik_v[2] = z3 - z1;

  rij_rik = (   rij_v[0] * rik_v[0]
              + rij_v[1] * rik_v[1]
              + rij_v[2] * rik_v[2] );

  rijrik = rij * rik;

  rij_p2 = pow(rij, 2.0);
  rik_p2 = pow(rik, 2.0);

  rij_p3 = pow(rij, 3.0);
  rik_p3 = pow(rik, 3.0);

  rijrik_p3 = rij * rik_p3;
  rikrij_p3 = rik * rij_p3;

  inv_rijrik = 1.0 / rijrik;

  inv_rijrik_p3 = 1.0 / rijrik_p3;
  inv_rikrij_p3 = 1.0 / rikrij_p3;

  theta_ijk = rij_rik * inv_rijrik;

  theta_const_1 = rij_rik * inv_rikrij_p3;
  theta_const_2 = rij_rik * inv_rijrik_p3;

  theta_ijk_dx = - ( rij_v[0] + rik_v[0] ) * inv_rijrik
                 + rij_v[0] * theta_const_1
                 + rik_v[0] * theta_const_2;
  theta_ijk_dy = - ( rij_v[1] + rik_v[1] ) * inv_rijrik
                 + rij_v[1] * theta_const_1
                 + rik_v[1] * theta_const_2;
  theta_ijk_dz = - ( rij_v[2] + rik_v[2] ) * inv_rijrik
                 + rij_v[2] * theta_const_1
                 + rik_v[2] * theta_const_2;

  theta_ijk_dx1 =   ( rik_v[0] * inv_rijrik )
                  - theta_const_1 * rij_v[0];
  theta_ijk_dy1 =   ( rik_v[1] * inv_rijrik )
                  - theta_const_1 * rij_v[1];
  theta_ijk_dz1 =   ( rik_v[2] * inv_rijrik )
                  - theta_const_1 * rij_v[2];

  theta_ijk_dx2 =   ( rij_v[0] * inv_rijrik )
                  - theta_const_2 * rik_v[0];
  theta_ijk_dy2 =   ( rij_v[1] * inv_rijrik )
                  - theta_const_2 * rik_v[1];
  theta_ijk_dz2 =   ( rij_v[2] * inv_rijrik )
                  - theta_const_2 * rik_v[2];


  fc1 = fc(rij);
  fc2 = fc(rik);

  fc_dx12 = fc_deriv(rij, x1, x2);
  fc_dy12 = fc_deriv(rij, y1, y2);
  fc_dz12 = fc_deriv(rij, z1, z2);

  fc_dx13 = fc_deriv(rik, x1, x3);
  fc_dy13 = fc_deriv(rik, y1, y3);
  fc_dz13 = fc_deriv(rik, z1, z3);

  g5_const_x =   fc_dx12 * fc2 + fc1 * fc_dx13;
  g5_const_y =   fc_dy12 * fc2 + fc1 * fc_dy13;
  g5_const_z =   fc_dz12 * fc2 + fc1 * fc_dz13;

  fc_ij_ik = fc1 * fc2;


  for (int ig5 = 0; ig5 < num_g5; ig5++) {

    exp_ij_ik = exp( -eta5[ig5] * ( rij_p2 + rik_p2 ) );
    //exp_ij_ik = exp( -eta5[ig5] * ( pow(rij, 2.0) + pow(rik, 2.0) ) );

    g5_const_8 = 1.0 + lambda5[ig5] * theta_ijk;
    g5_const_1 = pow( g5_const_8, zeta5[ig5] );
    g5_const_2 = pow( g5_const_8, zeta5[ig5] - 1.0 );
    g5_const_7 = g5_const_1 * exp_ij_ik;

    g5[ig5] += g5_const_7 * fc_ij_ik;

    g5_const_3 = exp_ij_ik * fc_ij_ik;
    g5_const_4 = g5_const_2 * g5_const_3;

    g5_const_x0 = g5_const_4 * theta_ijk_dx;
    g5_const_y0 = g5_const_4 * theta_ijk_dy;
    g5_const_z0 = g5_const_4 * theta_ijk_dz;

    g5_const_x1 = g5_const_4 * theta_ijk_dx1;
    g5_const_y1 = g5_const_4 * theta_ijk_dy1;
    g5_const_z1 = g5_const_4 * theta_ijk_dz1;

    g5_const_x2 = g5_const_4 * theta_ijk_dx2;
    g5_const_y2 = g5_const_4 * theta_ijk_dy2;
    g5_const_z2 = g5_const_4 * theta_ijk_dz2;

    g5_const_5 = zeta5[ig5] * lambda5[ig5];
    g5_const_6 = -2.0 * g5_const_1 * eta5[ig5] * g5_const_3;

//  (i,i)
    g5_deriv[i][0][ig5] +=   g5_const_5 * g5_const_x0
                           - g5_const_6 * ( rij_v[0] + rik_v[0] )
                           + g5_const_7 * g5_const_x;
    g5_deriv[i][1][ig5] +=   g5_const_5 * g5_const_y0
                           - g5_const_6 * ( rij_v[1] + rik_v[1] )
                           + g5_const_7 * g5_const_y;
    g5_deriv[i][2][ig5] +=   g5_const_5 * g5_const_z0
                           - g5_const_6 * ( rij_v[2] + rik_v[2] )
                           + g5_const_7 * g5_const_z;

//  (i,j)
    g5_deriv[j][0][ig5] +=   g5_const_5 * g5_const_x1
                           + g5_const_6 * rij_v[0]
                           - g5_const_7 * fc_dx12 * fc2;
    g5_deriv[j][1][ig5] +=   g5_const_5 * g5_const_y1
                           + g5_const_6 * rij_v[1]
                           - g5_const_7 * fc_dy12 * fc2;
    g5_deriv[j][2][ig5] +=   g5_const_5 * g5_const_z1
                           + g5_const_6 * rij_v[2]
                           - g5_const_7 * fc_dz12 * fc2;

//  (i,k)
    g5_deriv[k][0][ig5] +=   g5_const_5 * g5_const_x2
                           + g5_const_6 * rik_v[0]
                           - g5_const_7 * fc_dx13 * fc1;

    g5_deriv[k][1][ig5] +=   g5_const_5 * g5_const_y2
                           + g5_const_6 * rik_v[1]
                           - g5_const_7 * fc_dy13 * fc1;

    g5_deriv[k][2][ig5] +=   g5_const_5 * g5_const_z2
                           + g5_const_6 * rik_v[2]
                           - g5_const_7 * fc_dz13 * fc1;


  } // for ig5


}

/* ---------------------------------------------------------------------- */
void PairNNPTorch::arraynnp()
{
  int n;

  memory->create(hidden_a,nhidden_a,"pair:nnp3:hidden_a");
  for (n = 0; n < nhidden_a; n++) hidden_a[n] = 0.0;
  memory->create(hidden_b,nhidden_b,"pair:nnp3:hidden_b");
  for (n = 0; n < nhidden_b; n++) hidden_b[n] = 0.0;

  // input
  memory->create(input_a,layer_a[0]+1,"pair:nnp3:input_a");
  memory->create(input_b,layer_b[0]+1,"pair:nnp3:input_b");

  // dGdx, dGdy, dGdz
  memory->create(dGdx_a,layer_a[0],"pair:nnp3:dGdx_a");
  memory->create(dGdy_a,layer_a[0],"pair:nnp3:dGdy_a");
  memory->create(dGdz_a,layer_a[0],"pair:nnp3:dGdz_a");

  memory->create(dGdx_b,layer_b[0],"pair:nnp3:dGdx_b");
  memory->create(dGdy_b,layer_b[0],"pair:nnp3:dGdy_b");
  memory->create(dGdz_b,layer_b[0],"pair:nnp3:dGdz_b");

  memory->create(g2_a_a,g_a[0],"pair:nnp3:g2_a_a");
  for (n = 0; n < g_a[0]; n++) g2_a_a[n] = 0.0;
  memory->create(g2_a_b,g_a[1],"pair:nnp3:g2_a_b");
  for (n = 0; n < g_a[1]; n++) g2_a_b[n] = 0.0;
  memory->create(g5_a_aa,g_a[2],"pair:nnp3:g5_a_aa");
  for (n = 0; n < g_a[2]; n++) g5_a_aa[n] = 0.0;
  memory->create(g5_a_ab,g_a[3],"pair:nnp3:g5_a_ab");
  for (n = 0; n < g_a[3]; n++) g5_a_ab[n] = 0.0;
  memory->create(g5_a_bb,g_a[4],"pair:nnp3:g5_a_bb");
  for (n = 0; n < g_a[4]; n++) g5_a_bb[n] = 0.0;

  memory->create(g2_b_a,g_b[0],"pair:nnp3:g2_b_a");
  for (n = 0; n < g_b[0]; n++) g2_b_a[n] = 0.0;
  memory->create(g2_b_b,g_b[1],"pair:nnp3:g2_b_b");
  for (n = 0; n < g_b[1]; n++) g2_b_b[n] = 0.0;
  memory->create(g5_b_aa,g_b[2],"pair:nnp3:g5_b_aa");
  for (n = 0; n < g_b[2]; n++) g5_b_aa[n] = 0.0;
  memory->create(g5_b_ab,g_b[3],"pair:nnp3:g5_b_ab");
  for (n = 0; n < g_b[3]; n++) g5_b_ab[n] = 0.0;
  memory->create(g5_b_bb,g_b[4],"pair:nnp3:g5_b_bb");
  for (n = 0; n < g_b[4]; n++) g5_b_bb[n] = 0.0;


}
