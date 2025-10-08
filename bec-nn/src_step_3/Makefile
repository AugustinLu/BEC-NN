TARGET = step_3.out

OBJECTS = allocarray.o \
          read_input_nnp4.o \
          param_read_g2.o \
          param_read_g5.o \
          read_io4.o \
          sf_1.o \
          sf_2_g2.o sf_2_g5.o sf_2.o \
          sf_3_g2.o sf_3_g5.o sf_3.o \
          sf_4_g2.o sf_4_g5.o sf_4.o \
          main_sf.o

MOD_FILES = allocarray.mod #parameters.mod

#FC = mpiifort -O1 -shared-intel -mcmodel=large -heap-arrays -traceback -fp-model strict
#FC = ifort -O1 -qopenmp -shared-intel -mcmodel=large
#Debag
#FC = ifort -O0 -qopenmp -check all -warn all -std -gen_interfaces -fpe0 -ftrapuv -traceback -shared-intel -mcmodel=large
#FC = mpifort -O1 -mcmodel=large -fstack-arrays -fbacktrace -ffpe-trap=zero,overflow,underflow -ffree-line-length-none -fallow-argument-mismatch 
#FC = mpifort -O1 -g -fbacktrace -ffpe-trap=zero,overflow,underflow -fcheck=all -ffree-line-length-none -fallow-argument-mismatch
FC = mpifort -O2 -ffree-line-length-none -fallow-argument-mismatch
#FFLAGS = -I/home/shimizu/intel/compilers_and_libraries_2018.1.163/linux/compiler/include
FFLAGS = #-I/home/shimizu/intel/compilers_and_libraries_2018.1.163/linux/compiler/lib/intel64_lin
LDFLAGS = #-openmp

#MKLROOT  = /opt/intel/composer_xe_2011/mkl
#FFLAGS  += -I${MKLROOT}/include/ia32 -I${MKLROOT}/include
#LDFLAGS += -L${MKLROOT}/lib/ia32 ${MKLROOT}/lib/ia32/libmklblas95.a

.SUFFIXES: .o .f90
.f90.o:
	${FC} -c $<

${TARGET}: ${OBJECTS}
	${FC} -o $@ ${OBJECTS} ${LDFLAGS} ${FFLAGS}

	cp ${TARGET} ../

.PHONY: clean
clean:
	${RM} ${TARGET} ${OBJECTS} ${MOD_FILES}
