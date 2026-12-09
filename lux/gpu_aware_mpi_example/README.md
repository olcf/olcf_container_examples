There are two examples demonstrated here: 
1. A minimal container with only MPICH installed that requires libraries bound from the host
2. MPICH and OpenMPI containers that are fully self contained, that don't require binding libraries
   from the host

# Minimal container

Build the container with

```
apptainer build ./ubuntumpich501rocm7141_minimal.sif ./ubuntumpich501rocm7141_minimal.def
```

Submit the job with
```
sbatch submit_mpich_minimal.sbatch
```

# Fully self contained container

Build the MPICH and OpenMPI containers with

```
apptainer build ./ubunturocm7141mpibase.sif ./ubunturocm7141mpibase.def
apptainer build ./ubuntumpich501rocm7141_complete.sif ./ubuntumpich501rocm7141_complete.def
apptainer build ./ubuntuopenmpi5010rocm7141_complete.sif ./ubuntuopenmpi5010rocm7141_complete.def
```

There are two different submit scripts for the MPICH and OpenMPI containers
```
sbatch ./submit_mpich_complete.sbatch
sbatch ./submit_openmpi_complete.sbatch
```
