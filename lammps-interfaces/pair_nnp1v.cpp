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
#include "pair_nnp1v.h"
#include "atom.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "force.h"
#include "comm.h"
#include "memory.h"
#include "error.h"

#include "math_const.h"

using namespace LAMMPS_NS;
using namespace MathConst;

#define MAXLINE 2048 //1024
#define DELTA 4

/* ---------------------------------------------------------------------- */

PairNNP1v::PairNNP1v(LAMMPS *lmp) : Pair(lmp)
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
  layer_a = NULL;
  weight_a = NULL;
  eta2_a_a = NULL;
  rs2_a_a = NULL;
  eta5_a_aa = NULL;
  theta5_a_aa = NULL;
  zeta5_a_aa = NULL;
  lambda5_a_aa = NULL;
  g2_a_a_max = NULL;
  g5_a_aa_max = NULL;
  g2_a_a_min = NULL;
  g5_a_aa_min = NULL;
  g2_a_a_maxmin = NULL;
  g5_a_aa_maxmin = NULL;
  g2_a_a = NULL;
  g5_a_aa = NULL;
  g2_deriv_a_a = NULL;
  g5_deriv_a_aa = NULL;
  hidden_a = NULL;
  input_a = NULL;
  dGdx_a = NULL;
  dGdy_a = NULL;
  dGdz_a = NULL;

}

/* ----------------------------------------------------------------------
   check if allocated, since class can be destructed when incomplete
------------------------------------------------------------------------- */

PairNNP1v::~PairNNP1v()
{

  if (copymode) return;

  if (elements)
    for (int i = 0; i < nelements; i++) delete [] elements[i];

  delete [] elements;
  memory->destroy(params);
  memory->destroy(elem2param);

  memory->destroy(g_a);
  memory->destroy(layer_a);
  memory->destroy(weight_a);
  memory->destroy(eta2_a_a);
  memory->destroy(rs2_a_a);
  memory->destroy(eta5_a_aa);
  memory->destroy(theta5_a_aa);
  memory->destroy(zeta5_a_aa);
  memory->destroy(lambda5_a_aa);
  memory->destroy(g2_a_a_max);
  memory->destroy(g5_a_aa_max);
  memory->destroy(g2_a_a_min);
  memory->destroy(g5_a_aa_min);
  memory->destroy(g2_a_a_maxmin);
  memory->destroy(g5_a_aa_maxmin);
  memory->destroy(g2_a_a);
  memory->destroy(g5_a_aa);
  memory->destroy(g2_deriv_a_a);
  memory->destroy(g5_deriv_a_aa);
  memory->destroy(hidden_a);
  memory->destroy(input_a);
  memory->destroy(dGdx_a);
  memory->destroy(dGdy_a);
  memory->destroy(dGdz_a);

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(neighshort);
    delete [] map;
  }

}

/* ---------------------------------------------------------------------- */
void PairNNP1v::compute(int eflag, int vflag)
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

  inum = list->inum;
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
  memory->create(g5_deriv_a_aa,nall,3,g_a[1],"pair:nnp1:g5_deriv_a_aa");
  for (i = 0; i < nall; i++) {
      for (j = 0; j < g_a[1]; j++) {
        g5_deriv_a_aa[i][0][j] = 0.0;
        g5_deriv_a_aa[i][1][j] = 0.0;
        g5_deriv_a_aa[i][2][j] = 0.0;
  }}


  // loop over full neighbor list of my atoms
  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    itype = map[type[i]]; // element
    xtmp = x[i][0]; ytmp = x[i][1]; ztmp = x[i][2];

    // SF : array size(num_g2), SF_deriv : array size(nall,3,num_g2)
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
      } // A-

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
                  g5_a_aa,g5_deriv_a_aa,g_a[1],
                  eta5_a_aa,lambda5_a_aa,zeta5_a_aa); 
          }
        } // A-

      } // for kk
    } // for jj

    // Energy i
    if (itype == 0) {
      hdnnp_e_a( g2_a_a,  g_a[0],
                 g5_a_aa, g_a[1],
                 hidden_a, evdwl ); 
    }
    if (evflag) ev_tally_full(i,2.0*evdwl,0.0,0.0,0.0,0.0,0.0);
    
    // Force i
    if (itype == 0) {
      hdnnp_f_a( g2_deriv_a_a,  g_a[0],
                 g5_deriv_a_aa, g_a[1],
                 i, hidden_a, fx, fy, fz );
    }
    f[i][0] += fx; f[i][1] += fy; f[i][2] += fz;

    // Force j
    for (jj = 0; jj < numshort; jj++) {
      j = neighshort[jj];
      jtype = map[type[j]];
      if (itype == 0) {
        hdnnp_f_a( g2_deriv_a_a,  g_a[0],
                   g5_deriv_a_aa, g_a[1],
                   j, hidden_a, fx, fy, fz );
      }
      f[j][0] += fx; f[j][1] += fy; f[j][2] += fz;

    } // jj2

    // initializaiton
    for (i = 0; i < nall; i++) {
    for (j = 0; j < 3; j++) {
      for (k = 0; k < g_a[0]; k++) g2_deriv_a_a[i][j][k] = 0.0;
      for (k = 0; k < g_a[1]; k++) g5_deriv_a_aa[i][j][k] = 0.0;
    }}

  } // for ii


  if (vflag_fdotr) virial_fdotr_compute();


  memory->destroy(g2_deriv_a_a);
  memory->destroy(g5_deriv_a_aa);

//vatom: virial for each atom

}

/* ---------------------------------------------------------------------- */

void PairNNP1v::allocate()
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

void PairNNP1v::settings(int narg, char **/*arg*/)
{

  if (narg != 0) error->all(FLERR,"Illegal pair_style command");

}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

void PairNNP1v::coeff(int narg, char **arg)
{

  int i,j,n;

  if (!allocated) allocate();

  if (narg != 3 + atom->ntypes)
    error->all(FLERR,"Incorrect args for pair coefficients");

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
  for (i = 3; i < narg; i++) {
    if (strcmp(arg[i],"NULL") == 0) {
      map[i-2] = -1;
      continue;
    }
    for (j = 0; j < nelements; j++)
      if (strcmp(arg[i],elements[j]) == 0) break;
    map[i-2] = j;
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

void PairNNP1v::init_style()
{

  if (atom->tag_enable == 0)
    error->all(FLERR,"Pair style NNP requires atom IDs");
  if (force->newton_pair == 0)
    error->all(FLERR,"Pair style NNP requires newton pair on");

  // need a full neighbor list

  int irequest = neighbor->request(this,instance_me);
  neighbor->requests[irequest]->half = 0;
  neighbor->requests[irequest]->full = 1;

  arraynnp();

}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairNNP1v::init_one(int i, int j)
{

  if (setflag[i][j] == 0) error->all(FLERR,"All pair coeffs are not set");


  return cutmax;

}

/* ---------------------------------------------------------------------- */

void PairNNP1v::read_file(char *file)
{
  //Read file decleared in pair_coeff tag

  memory->sfree(params);
  params = NULL;
  nparams = maxparam = 0;

  // open file on proc 0

  FILE *fp;
  if (comm->me == 0) {
    fp = force->open_potential(file);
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
    nsuji = atom->count_words(sen);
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
      else if (strcmp(mojiretsu,"num_g5_a_aa") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        g_a[1] = atof(mojiretsu);
      }
      else if (strcmp(mojiretsu,"nlayer_a") == 0) {
        mojiretsu = strtok(NULL," \t\n\r\f");
        if (mojiretsu == NULL) return;
        nlayer_a = atof(mojiretsu);
        layer_a = new int[nlayer_a];
        layer_a[0] =   g_a[0]  + g_a[1];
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
        nsuji = atom->count_words(sen2);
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
          nsuji = atom->count_words(sen2);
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
        nsuji = atom->count_words(sen2);
        if (nsuji == 0) continue;
        while (nsuji < 4*g_a[1]) {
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
          nsuji = atom->count_words(sen2);
        }
        char **suji = new char*[ 4*g_a[1]+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        eta5_a_aa    = new double[ g_a[1] ];
        theta5_a_aa  = new double[ g_a[1] ];
        zeta5_a_aa   = new double[ g_a[1] ];
        lambda5_a_aa = new double[ g_a[1] ];
        for (int i=0; i<g_a[1]; i++) {
          eta5_a_aa[i]    = atof( suji[4*i] );
          theta5_a_aa[i]  = atof( suji[4*i+1] );
          zeta5_a_aa[i]   = atof( suji[4*i+2] );
          lambda5_a_aa[i] = atof( suji[4*i+3] );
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
        nsuji = atom->count_words(sen2);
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
          nsuji = atom->count_words(sen2);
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
        g2_a_a_maxmin = new double[ g_a[0] ];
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
        nsuji = atom->count_words(sen2);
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
          nsuji = atom->count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
        dummyi = atof( suji[0] );
        g2_a_a_min[dummyi] = atof( suji[1] );
        g2_a_a_maxmin[dummyi] = 1.0/(g2_a_a_max[dummyi] - g2_a_a_min[dummyi]);
        delete [] suji,sen2,moji;
        }
      }
      else if (strcmp(mojiretsu,"g5_a_aa_max") == 0) {
        g5_a_aa_max = new double[ g_a[1] ];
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
        nsuji = atom->count_words(sen2);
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
          nsuji = atom->count_words(sen2);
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
        g5_a_aa_min = new double[ g_a[1] ];
        g5_a_aa_maxmin = new double[ g_a[1] ];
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
        nsuji = atom->count_words(sen2);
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
          nsuji = atom->count_words(sen2);
        }
        char **suji = new char*[ 2+1 ];
        nsuji = 0;
        suji[nsuji++] = strtok(sen2," \t\n\r\f");
        while ((suji[nsuji++] = strtok(NULL," \t\n\r\f"))) continue;
          dummyi = atof( suji[0] );
          g5_a_aa_min[dummyi] = atof( suji[1] );
          g5_a_aa_maxmin[dummyi] = 1.0/(g5_a_aa_max[dummyi] - g5_a_aa_min[dummyi]);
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
          nsuji = atom->count_words(sen2);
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
            nsuji = atom->count_words(sen2);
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
      mojiretsu = strtok(NULL," \t\n\r\f");
    } // while (mojiretsu)
    if(end_of_weight_a) break;
  } // while (1)


  // count nhidden
  nhidden_a = 0;
  for (int i = 1; i < nlayer_a-1; i++) {
    nhidden_a += layer_a[i] + 1;
  }

}

/* ---------------------------------------------------------------------- */

void PairNNP1v::setup_params()
{

  int i,j,k,m,n;

  // cutoff distance
  cutmax = rc;

}

/* ---------------------------------------------------------------------- */
void PairNNP1v::sf_g2(int i, int j, double rij,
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

double PairNNP1v::fc(double rij)
{
  return 0.5 * ( cos( ( MY_PI * rij )/rc ) + 1.0 );
}

/* ---------------------------------------------------------------------- */

double PairNNP1v::fc_deriv(double rij, double xi, double xj)
{
  return -( 0.5 * MY_PI * ( xi - xj ) * sin( ( MY_PI * rij )/rc ) )
          /( rc * rij ); 
}

/* ---------------------------------------------------------------------- */

void PairNNP1v::sf_g5(int i, int j, int k, double rij, double rik,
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


/*
  theta_ijk = (   rij_v[0] * rik_v[0] 
                + rij_v[1] * rik_v[1]
                + rij_v[2] * rik_v[2] )
              /( rij * rik );

  theta_ijk_dx = -( rij_v[0] + rik_v[0] )/( rij * rik )
                 + ( (   rij_v[0] * rik_v[0] 
                       + rij_v[1] * rik_v[1] 
                       + rij_v[2] * rik_v[2] )
                     * rij_v[0] )
                   /( pow( rij, 3.0 ) * rik )
                 + ( (   rij_v[0] * rik_v[0]
                       + rij_v[1] * rik_v[1] 
                       + rij_v[2] * rik_v[2] )
                     * rik_v[0] )
                   /( rij * pow( rik, 3.0 ) );

  theta_ijk_dy = -( rij_v[1] + rik_v[1] )/( rij * rik )
                 + ( (   rij_v[0] * rik_v[0] 
                       + rij_v[1] * rik_v[1] 
                       + rij_v[2] * rik_v[2] )
                     * rij_v[1] )
                   /( pow( rij, 3.0 ) * rik )
                 + ( (   rij_v[0] * rik_v[0]
                       + rij_v[1] * rik_v[1] 
                       + rij_v[2] * rik_v[2] )
                     * rik_v[1] )
                   /( rij * pow( rik, 3.0 ) );

  theta_ijk_dz = -( rij_v[2] + rik_v[2] )/( rij * rik )
                 + ( (   rij_v[0] * rik_v[0] 
                       + rij_v[1] * rik_v[1] 
                       + rij_v[2] * rik_v[2] )
                     * rij_v[2] )
                   /( pow( rij, 3.0 ) * rik )
                 + ( (   rij_v[0] * rik_v[0]
                       + rij_v[1] * rik_v[1] 
                       + rij_v[2] * rik_v[2] )
                     * rik_v[2] )
                   /( rij * pow( rik, 3.0 ) );

  theta_ijk_dx1 =   ( ( x3 - x1 )/( rij * rik ) ) 
                  - (   rij_v[0] * rik_v[0]
                      + rij_v[1] * rik_v[1]
                      + rij_v[2] * rik_v[2] )
                    * ( x2 - x1 )/( pow( rij, 3.0 ) * rik );

  theta_ijk_dy1 =   ( ( y3 - y1 )/( rij * rik ) ) 
                  - (   rij_v[0] * rik_v[0]
                      + rij_v[1] * rik_v[1]
                      + rij_v[2] * rik_v[2] )
                    * ( y2 - y1 )/( pow( rij, 3.0 ) * rik );

  theta_ijk_dz1 =   ( ( z3 - z1 )/( rij * rik ) ) 
                  - (   rij_v[0] * rik_v[0]
                      + rij_v[1] * rik_v[1]
                      + rij_v[2] * rik_v[2] )
                    * ( z2 - z1 )/( pow( rij, 3.0 ) * rik );

  theta_ijk_dx2 =   ( ( x2 - x1 )/( rij * rik ) ) 
                  - (   rij_v[0] * rik_v[0]
                      + rij_v[1] * rik_v[1]
                      + rij_v[2] * rik_v[2] )
                    * ( x3 - x1 )/( rij * pow( rik, 3.0 ) );

  theta_ijk_dy2 =   ( ( y2 - y1 )/( rij * rik ) ) 
                  - (   rij_v[0] * rik_v[0]
                      + rij_v[1] * rik_v[1]
                      + rij_v[2] * rik_v[2] )
                    * ( y3 - y1 )/( rij * pow( rik, 3.0 ) );

  theta_ijk_dz2 =   ( ( z2 - z1 )/( rij * rik ) ) 
                  - (   rij_v[0] * rik_v[0]
                      + rij_v[1] * rik_v[1]
                      + rij_v[2] * rik_v[2] )
                    * ( z3 - z1 )/( rij * pow( rik, 3.0 ) );
*/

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

/*
//  (i,i)
    g5_deriv[i][0][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dx * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( ( x1 - x2 ) + ( x1 - x3 ) )
                                 * fc_ij_ik
                                 + ( exp_ij_ik * g5_const_x ) );

    g5_deriv[i][1][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dy * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( ( y1 - y2 ) + ( y1 - y3 ) )
                                 * fc_ij_ik
                                 + ( exp_ij_ik * g5_const_y ) );

    g5_deriv[i][2][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dz * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( ( z1 - z2 ) + ( z1 - z3 ) )
                                 * fc_ij_ik
                                 + ( exp_ij_ik * g5_const_z ) );

//  (i,j)
    g5_deriv[j][0][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dx1 * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( x2 - x1 ) * fc_ij_ik
                                 - exp_ij_ik * fc_deriv(rij, x1, x2) * fc(rik) );

    g5_deriv[j][1][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dy1 * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( y2 - y1 ) * fc_ij_ik
                                 - exp_ij_ik * fc_deriv(rij, y1, y2) * fc(rik) );

    g5_deriv[j][2][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dz1 * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( z2 - z1 ) * fc_ij_ik
                                 - exp_ij_ik * fc_deriv(rij, z1, z2) * fc(rik) );

//  (i,k)
    g5_deriv[k][0][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dx2 * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( x3 - x1 ) * fc_ij_ik
                                 - exp_ij_ik * fc_deriv(rik, x1, x3) * fc(rij) );

    g5_deriv[k][1][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dy2 * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( y3 - y1 ) * fc_ij_ik
                                 - exp_ij_ik * fc_deriv(rik, y1, y3) * fc(rij) );

    g5_deriv[k][2][ig5] +=   zeta5[ig5] * g5_const_2 * lambda5[ig5] 
                             * theta_ijk_dz2 * exp_ij_ik * fc_ij_ik
                           + g5_const_1 
                             * ( -2.0 * eta5[ig5] * exp_ij_ik
                                 * ( z3 - z1 ) * fc_ij_ik
                                 - exp_ij_ik * fc_deriv(rik, z1, z3) * fc(rij) );
*/

  } // for ig5

}

/* ---------------------------------------------------------------------- */
void PairNNP1v::hdnnp_e_a(double *(&g2_a_a),  int num_g2_a_a,
                          double *(&g5_a_aa), int num_g5_a_aa, 
                          double *(&hidden_a), double &eng )
// eng: energy
{
  int i,j,k,m,n,ig5,dummyi;
  double g5_const_3;

  //g5_a_aa
  for (ig5 = 0; ig5 < num_g5_a_aa; ig5++) {
    g5_const_3 = pow( 2.0, 1.0 - zeta5_a_aa[ig5] );
    g5_a_aa[ig5] = g5_a_aa[ig5] * g5_const_3;
  } // ig5

  /*------------------------
     preparation of input
  ------------------------*/
  // g2_a_* & g5_a_**
  input_a[0] = 1.0;
  for (j = 0; j < num_g2_a_a; j++) {
    input_a[j+1] = 2.0 * ( g2_a_a[j] - g2_a_a_min[j] ) * g2_a_a_maxmin[j] - 1.0;
    //input_a[j+1] = ( 2.0*( g2_a_a[j] - g2_a_a_min[j] ) )/
                   //( g2_a_a_max[j] - g2_a_a_min[j] ) - 1.0;
  }
  dummyi = num_g2_a_a;
  for (j = 0; j < num_g5_a_aa; j++) {
    k = dummyi + j;
    input_a[k+1] = 2.0 * ( g5_a_aa[j] - g5_a_aa_min[j] ) * g5_a_aa_maxmin[j] - 1.0;
    //input_a[k+1] = ( 2.0*( g5_a_aa[j] - g5_a_aa_min[j] ) )/
                   //( g5_a_aa_max[j] - g5_a_aa_min[j] ) - 1.0;
  }

  // initialization
  for (n = 0; n < nhidden_a; n++) hidden_a[n] = 0.0;

  /*---------------
     energy loop
  ---------------*/
  if (nlayer_a == 4) {

    int l1,l2,h,h_pre,w,w_pre;
    h_pre = 0; w_pre = 0;
    /*------------------
       1st hidden layer
    --------------------*/
    hidden_a[0] = 1.0;
    for (l2 = 1; l2 <= layer_a[1]; l2++) {
      h = l2;
      for (l1 = 0; l1 <= layer_a[0]; l1++) {
        w = ( l2 - 1 )*( layer_a[0] + 1 ) + ( l1 );
        hidden_a[h] += weight_a[w] * input_a[l1];
      } // for l1
    } // for l2
    for (l2 = 1; l2 <= layer_a[1]; l2++) {
      h = l2;
      hidden_a[h] = tanh( hidden_a[h] );
    } // for l2
    /*-------------------------------------------
       2nd hidden layer
    ---------------------------------------------*/
    w_pre = ( layer_a[0] + 1 ) * layer_a[1];
    h_pre = layer_a[1] + 1;
    hidden_a[h_pre] = 1.0;
    for (l2 = 1; l2 <= layer_a[2]; l2++) {
      h = h_pre + l2;
      for (l1 = 0; l1 <= layer_a[1]; l1++) {
        w = w_pre + ( l2 - 1 )*( layer_a[1] + 1 ) + l1 ;
        hidden_a[h] += weight_a[w] * hidden_a[l1];
      } // for l1
    } // for l2
    for (l2 = 1; l2 <= layer_a[2]; l2++) {
      h = h_pre + l2;
      hidden_a[h] = tanh( hidden_a[h] );
    } // for l2
    /*---------------
       atomic energy
    -----------------*/
    w_pre =   ( layer_a[0] + 1 ) * layer_a[1] 
            + ( layer_a[ nlayer_a - 3 ] + 1 ) * layer_a[ nlayer_a - 2 ];
    eng = 0.0;
    for (l1 = 0; l1 <= layer_a[ nlayer_a - 2 ]; l1++) {
      w = w_pre + l1;
      h = ( layer_a[1] + 1 ) + l1;
      eng += weight_a[w] * hidden_a[h];
    } // for l1


  } // if nlayer_a == 4


  /*------------------------
     deallocate variables
  ------------------------*/ 
  //for (n = 0; n < nhidden_a; n++) hidden_a[n] = 0.0;

  for (n = 0; n < num_g2_a_a; n++) g2_a_a[n] = 0.0;
  for (n = 0; n < num_g5_a_aa; n++) g5_a_aa[n] = 0.0;


}

/* ---------------------------------------------------------------------- */
void PairNNP1v::hdnnp_f_a(double ***(&g2_deriv_a_a),  int num_g2_a_a,
                          double ***(&g5_deriv_a_aa), int num_g5_a_aa, 
                          int ii, double *(&hidden_a), double &fx, double &fy, double &fz )
{
  int i,j,k,m,n,ig5,dummyi;
  double g5_const_3;

  fx = 0.0; fy = 0.0; fz = 0.0;

  for (ig5 = 0; ig5 < num_g5_a_aa; ig5++) {
    g5_const_3 = pow( 2.0, 1.0 - zeta5_a_aa[ig5] );
    g5_deriv_a_aa[ii][0][ig5] = g5_deriv_a_aa[ii][0][ig5] * g5_const_3;
    g5_deriv_a_aa[ii][1][ig5] = g5_deriv_a_aa[ii][1][ig5] * g5_const_3;
    g5_deriv_a_aa[ii][2][ig5] = g5_deriv_a_aa[ii][2][ig5] * g5_const_3;
  } // ig5


  /*------------------------
     preparation of input
  ------------------------*/
  // g2_deriv_a_* & g5_deriv_a_**
    for (k = 0; k < num_g2_a_a; k++) {
      dGdx_a[k] = 2.0 * g2_deriv_a_a[ii][0][k] * g2_a_a_maxmin[k];
      dGdy_a[k] = 2.0 * g2_deriv_a_a[ii][1][k] * g2_a_a_maxmin[k];
      dGdz_a[k] = 2.0 * g2_deriv_a_a[ii][2][k] * g2_a_a_maxmin[k];
      //dGdx_a[k] = 2.0*g2_deriv_a_a[ii][0][k]/( g2_a_a_max[k] - g2_a_a_min[k] );
      //dGdy_a[k] = 2.0*g2_deriv_a_a[ii][1][k]/( g2_a_a_max[k] - g2_a_a_min[k] );
      //dGdz_a[k] = 2.0*g2_deriv_a_a[ii][2][k]/( g2_a_a_max[k] - g2_a_a_min[k] );
    } // for k
    dummyi = num_g2_a_a;
    for (k = 0; k < num_g5_a_aa; k++) {
      m = dummyi + k;
      dGdx_a[m] = 2.0 * g5_deriv_a_aa[ii][0][k] * g5_a_aa_maxmin[k];
      dGdy_a[m] = 2.0 * g5_deriv_a_aa[ii][1][k] * g5_a_aa_maxmin[k];
      dGdz_a[m] = 2.0 * g5_deriv_a_aa[ii][2][k] * g5_a_aa_maxmin[k];
      //dGdx_a[m] = 2.0*g5_deriv_a_aa[ii][0][k]/( g5_a_aa_max[k] - g5_a_aa_min[k] );
      //dGdy_a[m] = 2.0*g5_deriv_a_aa[ii][1][k]/( g5_a_aa_max[k] - g5_a_aa_min[k] );
      //dGdz_a[m] = 2.0*g5_deriv_a_aa[ii][2][k]/( g5_a_aa_max[k] - g5_a_aa_min[k] );
    } // for k


  /*--------------
     force loop
  --------------*/
  if (nlayer_a == 4) {
    int w1,w2,w2_pre,w3,w3_pre,h1,h2,h2_pre;
    double dummy,dummy1,dummy2;

    w2_pre = ( 1 + layer_a[0] ) * layer_a[1];
    w3_pre = w2_pre + ( 1 + layer_a[1] ) * layer_a[2];
    h2_pre = 1 + layer_a[1];
    for (int l0 = 1; l0 <= layer_a[0]; l0++){
    for (int l1 = 1; l1 <= layer_a[1]; l1++){
      w1 = ( 1 + layer_a[0] )*( l1 - 1 ) + l0;
      h1 = l1;
      dummy1 = weight_a[w1] * ( 1.0 - pow(hidden_a[h1], 2.0) );
    for (int l2 = 1; l2 <= layer_a[2]; l2++){
      w2 = w2_pre + ( 1 + layer_a[1] )*( l2 - 1 ) + l1;
      h2 = h2_pre + l2;
      dummy2 = weight_a[w2] * ( 1.0 - pow(hidden_a[h2], 2.0) );
    for (int l3 = 1; l3 <= layer_a[3]; l3++){
      w3 = w3_pre + ( 1 + layer_a[2] )*( l3 - 1 ) + l2;
      dummy = weight_a[w3] * dummy1 * dummy2;
      //dummy =   weight_a[w1] * ( 1.0 - pow(hidden_a[h1], 2.0) ) 
      //        * weight_a[w2] * ( 1.0 - pow(hidden_a[h2], 2.0) )
      //        * weight_a[w3];
      fx += -dGdx_a[l0-1] * dummy;
      fy += -dGdy_a[l0-1] * dummy;
      fz += -dGdz_a[l0-1] * dummy;
    } // for l4
    } // for l3
    } // for l2
    } // for l1

  } // if nlayer_a == 4


}

/* ---------------------------------------------------------------------- */

void PairNNP1v::arraynnp()
{
  int n;

  memory->create(hidden_a,nhidden_a,"pair:nnp1:hidden_a");
  for (n = 0; n < nhidden_a; n++) hidden_a[n] = 0.0;

  // input
  memory->create(input_a,layer_a[0]+1,"pair:nnp1:input_a");

  // dGdx, dGdy, dGdz
  memory->create(dGdx_a,layer_a[0],"pair:nnp1:dGdx_a");
  memory->create(dGdy_a,layer_a[0],"pair:nnp1:dGdy_a");
  memory->create(dGdz_a,layer_a[0],"pair:nnp1:dGdz_a");

  memory->create(g2_a_a,g_a[0],"pair:nnp1:g2_a_a");
  for (n = 0; n < g_a[0]; n++) g2_a_a[n] = 0.0;
  memory->create(g5_a_aa,g_a[1],"pair:nnp1:g5_a_aa");
  for (n = 0; n < g_a[1]; n++) g5_a_aa[n] = 0.0;


}
