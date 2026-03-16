# Files needed for LAMMPS

The files in this directory are custom C++ implementations of NNP pair styles.

They should be copied into the `src/` directory of the LAMMPS source code prior to compilation. The `MANYBODY` package must be enabled.

## Compatibility

These interfaces have been updated and verified to compile against the stable release of **LAMMPS 2025**.

## Compilation Instructions (CMake)

```bash
# 1. Clone LAMMPS (stable branch)
git clone -b stable https://github.com/lammps/lammps.git

# 2. Copy the interface files into the source directory
cp lammps-interfaces/* lammps/src/

# 3. Create a build directory
cd lammps
mkdir build && cd build

# 4. Configure with CMake, ensuring the MANYBODY package is enabled
cmake ../cmake -DPKG_MANYBODY=yes

# 5. Compile LAMMPS
cmake --build . --parallel $(nproc)
```

## Compilation Instructions (Traditional Make)

```bash
# 1. Clone LAMMPS (stable branch)
git clone -b stable https://github.com/lammps/lammps.git

# 2. Copy the interface files into the source directory
cp lammps-interfaces/* lammps/src/

# 3. Navigate to the src directory
cd lammps/src

# 4. Enable the MANYBODY package
make yes-manybody

# 5. Compile LAMMPS (e.g., serial or MPI build)
make serial -j$(nproc)
# Or: make mpi -j$(nproc)
```
