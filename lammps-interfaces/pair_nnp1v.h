/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   http://lammps.sandia.gov, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS

PairStyle(nnp1v,PairNNP1v)

#else

#ifndef LMP_PAIR_NNP1V_H
#define LMP_PAIR_NNP1V_H

#include "pair.h"

namespace LAMMPS_NS {

class PairNNP1v : public Pair {
 public:
  PairNNP1v(class LAMMPS *);
  virtual ~PairNNP1v();
  virtual void compute(int, int);
  void settings(int, char **);
  void coeff(int, char **);
  virtual void init_style();
  double init_one(int, int);

 private:
  bigint num_atoms;
  bigint num_atoms_a;

 protected:
  struct Param {
    double lam1,lam2,lam3;
    double c,d,h;
    double gamma,powerm;
    double powern,beta;
    double biga,bigb,bigd,bigr;
    double cut,cutsq;
    double c1,c2,c3,c4;
    int ielement,jelement,kelement;
    int powermint;
    double Z_i,Z_j;              // added for TersoffZBL
    double ZBLcut,ZBLexpscale;
    double c5,ca1,ca4;           // added for TersoffMOD
    double powern_del;
    double c0;                   // added for TersoffMODC
  };

  Param *params;                // parameter set for an I-J-K interaction
  char **elements;              // names of unique elements
  int ***elem2param;            // mapping from element triplets to parameters
  int *map;                     // mapping from atom types to elements
  double cutmax;                // max cutoff for all elements
  int nelements;                // # of unique elements
  int nparams;                  // # of stored parameter sets
  int maxparam;                 // max # of parameter sets
  int maxshort;                 // size of short neighbor list array
  int *neighshort;              // short neighbor list array

  double rc;
  int nweight_a;
  double *weight_a;
  int *g_a;
  int nlayer_a;
  int *layer_a;
  //(natom_x,num_g2_x_x)
  double *g2_a_a;
  double *g5_a_aa;
  //(natom_x,natom,3,num_g2_x_x)
  double ***g2_deriv_a_a,***g5_deriv_a_aa;
  double *g2_a_a_max,*g5_a_aa_max;
  double *g2_a_a_min,*g5_a_aa_min;
  double *g2_a_a_maxmin,*g5_a_aa_maxmin;
  double *eta2_a_a,*rs2_a_a;
  double *eta5_a_aa,*theta5_a_aa,*zeta5_a_aa,*lambda5_a_aa;
  double *input_a;
  double *dGdx_a,*dGdy_a,*dGdz_a;
  int    nhidden_a;
  double *hidden_a;

  virtual void allocate();
  virtual void read_file(char *);
  virtual void setup_params();
  void arraynnp();
  void sf_g2(int, int, double,
             double, double, double, 
             double, double, double,
             double *&, double ***&, int,
             double *&, double *& );
  void sf_g5(int, int, int, double, double,
             double, double, double,
             double, double, double,
             double, double, double,
             double *&, double ***&, int,
             double *&, double *&, double *& );
  void hdnnp_e_a(double *&, int,
                 double *&, int,
                 double *&, double & );
  void hdnnp_f_a(double ***&, int,
                 double ***&, int,
                 int, double *&, double &, double &, double & );

  virtual double fc(double);
  virtual double fc_deriv(double,double,double);

};

}

#endif
#endif

/* ERROR/WARNING messages:

E: Illegal ... command

Self-explanatory.  Check the input script syntax and compare to the
documentation for the command.  You can use -echo screen as a
command-line option when running LAMMPS to see the offending line.

E: Incorrect args for pair coefficients

Self-explanatory.  Check the input script or data file.

E: Pair style Tersoff requires atom IDs

This is a requirement to use the Tersoff potential.

E: Pair style Tersoff requires newton pair on

See the newton command.  This is a restriction to use the Tersoff
potential.

E: All pair coeffs are not set

All pair coefficients must be set in the data file or by the
pair_coeff command before running a simulation.

E: Cannot open Tersoff potential file %s

The specified potential file cannot be opened.  Check that the path
and name are correct.

E: Incorrect format in Tersoff potential file

Incorrect number of words per line in the potential file.

E: Illegal Tersoff parameter

One or more of the coefficients defined in the potential file is
invalid.

E: Potential file has duplicate entry

The potential file has more than one entry for the same element.

E: Potential file is missing an entry

The potential file does not have a needed entry.

*/
