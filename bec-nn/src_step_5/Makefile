TARGET = step_5.out

OBJECTS = allocarray.o pre_random.o \
          read_input_nnp2.o read_io2.o read_layer_node2.o read_layer_node_frex2.o \
          energy_force_nnp2ab.o f_ef_deriv2ab.o \
          train2ab.o valid2ab.o \
          read_data_1.o read_data_2.o \
          timer.o blas.o linpack.o lbfgsb.o \
          main_training.o

MOD_FILES = allocarray.mod

#FC = mpiifort -O2 -shared-intel -mcmodel=large -heap-arrays -traceback -fp-model strict
#FC = mpifort -O1 -mcmodel=large -fstack-arrays -fbacktrace -ffpe-trap=zero,overflow,underflow -ffree-line-length-none -fallow-argument-mismatch
FC = mpifort -O2 -ffree-line-length-none -fallow-argument-mismatch

FFLAGS = #-I/home/shimizu/intel/compilers_and_libraries_2018.1.163/linux/compiler/lib/intel64_lin
LDFLAGS = #-openmp

#MKLROOT  = /opt/intel/compilers_and_libraries_2017.4.196/linux/mkl
#MKLPATH  = ${MKLROOT}/lib/intel64
#LDFLAGS = -L/$(MKLPATH) -Wl,--start-group -lmkl_scalapack_lp64 -lmkl_blacs_intelmpi_lp64 -lmkl_intel_lp64 -I/$(MKLROOT)/include/intel64 -lmkl_blas95_lp64 -lmkl_lapack95_lp64 -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -Wl,--end-group

LDFLAGS = -lopenblas -llapack

.SUFFIXES: .o .f90
.f90.o:
	${FC} -c $<

${TARGET}: ${OBJECTS}
	${FC} -o $@ ${OBJECTS} ${LDFLAGS} ${FFLAGS}

	cp ${TARGET} ../

.PHONY: clean
clean:
	${RM} ${TARGET} ${OBJECTS} ${MOD_FILES}
