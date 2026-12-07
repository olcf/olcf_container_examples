#!/bin/bash 
#SBATCH -t00:10:00 
#SBATCH -Astf007
#SBATCH -p batch
#SBATCH -N2
#SBATCH --gpus-per-node 8
#SBATCH --exclusive
#SBATCH -J lux_gpu_aware_mpi_example
#SBATCH -o logs/%x_%j.out


module reset
module unload xalt
module load mpich
module list



# We are setting this as a convenience that we pass to apptainer's --bind flag. What this does is
# mount the given directories from the host into the container so that they are visible within the
# container. So any application inside the container are able to reach the files in these locations
# on the host. We are binding these specific locations as they may be required for host Slurm. 
export APPTAINER_BINDPATH=/sw,/usr/share/libdrm,/var/spool/slurm,${PWD}



set -x
# works (for one node, two tasks per node, 1 gpu per task)
srun  -N1 --tasks-per-node 1  --gres-flags=allow-task-sharing --gpus-per-task=1 apptainer --silent exec --workdir `pwd`  ./ubuntumpich501rocm7141_complete.sif ldd /ping_pong_gpu_aware.exe
srun --mpi=pmi2 -N1 --tasks-per-node 2  --gres-flags=allow-task-sharing --gpus-per-task=1 apptainer --silent exec --workdir `pwd`  ./ubuntumpich501rocm7141_complete.sif /ping_pong_gpu_aware.exe
srun  -N1 --tasks-per-node 2  --gres-flags=allow-task-sharing --gpus-per-task=1 apptainer --silent exec --workdir `pwd`  ./ubuntumpich501rocm7141_complete.sif /ping_pong_gpu_aware.exe

# works (for two nodes, 1 task per node, 1 gpu per task)
## without affinity script
srun -N2 --tasks-per-node 1  --gres-flags=allow-task-sharing --gpus-per-task=1 apptainer --silent exec --workdir `pwd`  ./ubuntumpich501rocm7141_complete.sif /hello_jobstep/lux/hello_jobstep
srun -N2 --tasks-per-node 1  --gres-flags=allow-task-sharing --gpus-per-task=1 apptainer --silent exec --workdir `pwd`  ./ubuntumpich501rocm7141_complete.sif /ping_pong_gpu_aware.exe
## with affinity script
unset UCX_NET_DEVICES   # the default set of devices needs to be cleared.
export SLURM_UCX_PINNING_ENABLE=1
export SLURM_UCX_PINNING_VERBOSE=1
export SLURM_UCX_PINNING_ALLOW_TCP=1
#export UCX_TLS=sm,self,rocm_copy,rocm_ipc,cma,rc_verbs,tcp:aux,ud:aux
#export UCX_TLS=sm,self,rocm_copy,rocm_ipc,cma,rc_verbs,ud:aux
srun -N2 --tasks-per-node 1  --gres-flags=allow-task-sharing --gpus-per-task=1 \
    apptainer --silent exec --workdir `pwd`  ./ubuntumpich501rocm7141_complete.sif /ping_pong_gpu_aware.exe
