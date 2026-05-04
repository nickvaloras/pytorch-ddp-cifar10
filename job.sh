#!/bin/bash
#SBATCH -J cifar10_ddp_a30

## Wall time. E.g. 1h (DO NOT USE MORE THAN REQUIRED, try to learn to guesstimate)
#SBATCH --time=00:30:00

## Account to "charge" to/run against.
#SBATCH --account=cmda3634_rjh

## Partition/queue.
#SBATCH --partition=a30_normal_q
#SBATCH --qos=fal_a30_normal_base

### This requests 1 node, 1 task, 4 cores, 2 GPUs.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

## Slurm output and error files. Always include %j in names.
#SBATCH -o slurm.pytorch.gpu.%j.out
#SBATCH -e slurm.pytorch.gpu.%j.err

source pytorch/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
## Based on the visible CUDA devices we set the number of GPUs used.
IFS=',' read -r -a ngpus <<< "$CUDA_VISIBLE_DEVICES"

export MASTER_ADDR=localhost
export MASTER_PORT=29500

srun python cifar10_ddp.py --num-nodes 1 --node-id 0 --num-gpus ${#ngpus[@]}