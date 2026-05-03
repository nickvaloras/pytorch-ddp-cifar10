## The Slurm job script you used on Falcon

#!/bin/bash
#SBATCH -J minimal_working_pytorch_gpu

## Wall time. E.g. 1h (DO NOT USE MORE THAN REQUIRED, try to learn to guesstimate)
#SBATCH --time=00:10:00

## Account to "charge" to/run against.
#SBATCH --account=cmda3634_rjh

## Partition/queue.
#SBATCH --partition=l40s_normal_q

### This requests 1 node, 1 task, 4 cores, 2 GPUs.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2

## Slurm output and error files. Always include %j in names.
#SBATCH -o slurm.pytorch.gpu.%j.out
#SBATCH -e slurm.pytorch.gpu.%j.err

module load PyTorch/2.7.1-foss-2024a-CUDA-12.6.0

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
## Based on the visible CUDA devices we set the number of GPUs used.
IFS=',' read -r -a ngpus <<< "$CUDA_VISIBLE_DEVICES"

export MASTER_ADDR=localhost
export MASTER_PORT=29500

srun python test_multiple_gpus.py --num-gpus ${#ngpus[@]}
