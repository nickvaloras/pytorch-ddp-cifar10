# Distributed Training of WideResNet on CIFAR-10 with PyTorch DDP

Parallelizing a single-GPU PyTorch training script across two NVIDIA A30 GPUs using
PyTorch's `DistributedDataParallel` and the NCCL collective communication library,
and measuring how the observed speedup deviates from the ideal 2× — a study in the
gap between per-epoch throughput and end-to-end time-to-convergence.

---

## Overview

In data-parallel distributed training, the model is replicated on every GPU and the
training batch is split across them. Each replica runs a forward pass on its shard,
computes local gradients, and then participates in an **all-reduce** collective that
averages gradients across all replicas before the optimizer step. Because every
replica applies the same averaged gradient to the same starting weights, the model
copies stay bit-for-bit identical without any explicit weight synchronization.

This is the standard pattern that scales modern deep learning across multiple GPUs
and multiple nodes. PyTorch's `DistributedDataParallel` (DDP) implements it on top
of `torch.distributed`, with NCCL as the GPU-to-GPU communication backend.

The project starts from a single-GPU training script ([`cifar10.py`](./cifar10.py))
and produces a parallelized version ([`cifar10_ddp.py`](./cifar10_ddp.py)) that:

- Spawns one process per GPU via `torch.multiprocessing.spawn`
- Computes a global rank from the cluster topology (`node_id`, `local_rank`,
  `num_gpus`) and initializes a NCCL process group
- Shards the train and validation sets with `DistributedSampler`, reshuffling each
  epoch via `sampler.set_epoch(epoch)` to avoid identical orderings across replicas
- Wraps the model in `nn.parallel.DistributedDataParallel`, which hooks the
  gradient all-reduce into the backward pass automatically
- Aggregates per-rank metrics with `dist.reduce` (sum, for throughput) and
  `dist.all_reduce(op=ReduceOp.AVG)` (for validation loss and accuracy)
- Gates all logging on `rank == 0` to avoid duplicate output

## Model

WideResNet — a residual convolutional network with widened channels per block,
trained from scratch on CIFAR-10 (50,000 training images, 10,000 validation images,
10 classes, 32×32 RGB). Architecture is unchanged from the single-GPU baseline; the
only modifications are the DDP wiring described above.

## Usage

Single GPU:

```bash
python cifar10.py --epochs 10 --batch-size 32 --lr 0.001
```

Distributed across N GPUs on one node:

```bash
python cifar10_ddp.py \
    --num-nodes 1 \
    --node-id 0 \
    --num-gpus 2 \
    --epochs 10 \
    --batch-size 32 \
    --lr 0.001
```

On a Slurm cluster, see [`job.sh`](./job.sh) for an example submission script
targeting the `a30_normal_q` partition with 2 GPUs and 4 CPU cores.

## Benchmarks

Both runs were executed on a single Falcon node (`fal014`) on Virginia Tech's ARC
cluster, with identical hyperparameters (batch size 32 per replica, learning rate
0.001, Adam optimizer) and the same WideResNet architecture. The only variable was
the number of GPUs.

**Per-epoch metrics (steady state, epochs 2–N):**

| Configuration | Epoch time | Throughput (samples/sec) | Per-epoch speedup |
|---|---|---|---|
| 1× A30 | 33.58 s | 1,488 | 1.00× (baseline) |
| 2× A30 | 17.33 s | 2,880 | **1.94×** |

**End-to-end time to stopping criterion** (validation accuracy ≥ 0.85 for two
consecutive epochs):

| Configuration | Epochs to converge | Cumulative time | End-to-end speedup |
|---|---|---|---|
| 1× A30 | 7 | 240.05 s | 1.00× (baseline) |
| 2× A30 | 9 | 163.52 s | **1.47×** |

## Analysis

The two speedup numbers tell different stories. The **per-epoch speedup of 1.94×**
indicates the gradient all-reduce is small relative to the per-epoch compute on
this workload: doubling GPUs nearly doubles throughput, which is roughly the best
data parallelism can do. NCCL's ring-allreduce is bandwidth-efficient and the
WideResNet is compute-heavy enough that communication overlap with the backward
pass hides most of the cost.

The **end-to-end speedup of 1.47×**, however, is materially worse than the per-epoch
number. The gap comes from convergence dynamics, not from communication overhead:
the 2-GPU run uses an effective batch size of 64 (32 × 2 replicas), which produces
slightly noisier gradient estimates and a different optimization trajectory than
the 1-GPU baseline at batch size 32. As a result, the 2-GPU run needed **9 epochs**
to satisfy the stopping criterion versus **7 epochs** for the baseline — paying for
faster wall-clock per epoch with two extra epochs of training.

This is **Amdahl's law in a slightly unusual guise**. The classical formulation
states that the speedup of a parallelized program is bounded by the fraction of
serial work that cannot be parallelized:

```
S(p) = 1 / ((1 - f) + f/p)
```

where *f* is the parallelizable fraction and *p* is the processor count. Here, the
*compute itself* parallelizes almost perfectly (per-epoch 1.94× on p = 2 implies
f ≈ 0.97 if we attribute the gap purely to communication). But there is a second
serial dimension Amdahl's law doesn't directly capture: **the number of epochs
required to reach a target accuracy is itself a function of batch size**, and
scaling out increases effective batch size. The end-to-end speedup is therefore
bounded by the product of per-epoch speedup and the *convergence-rate ratio* — and
the latter degrades as we scale up.

Practical implications for scaling further:

- **Per-epoch scaling looks healthy on this hardware.** Going from 2 to 4 A30s
  should give roughly 3.5×–3.8× per-epoch throughput vs. the 1-GPU baseline, since
  communication is not yet the bottleneck.
- **End-to-end scaling will diverge further from ideal** unless the learning rate
  is scaled with batch size (linear scaling rule) or a warmup schedule is added to
  recover the convergence rate of the smaller-batch baseline.
- **The bottleneck shifts as GPU count grows.** At 2 GPUs, the bottleneck is
  convergence dynamics. At larger scales, gradient all-reduce bandwidth and
  data-loading throughput become the limiting factors.

The full per-epoch logs are in [`output.log`](./output.log) (2 GPU) and
[`output_1gpu.log`](./output_1gpu.log) (1 GPU baseline). A longer write-up of the
DDP implementation, metric aggregation reasoning, and rank-assignment topology is
in [`report.pdf`](./report.pdf).

## Tech Stack

- **PyTorch** — model definition, training loop, and the `torch.distributed`
  process group / `DistributedDataParallel` API
- **NCCL** — NVIDIA's collective communication library, used as the DDP backend
  for GPU-to-GPU all-reduce
- **CUDA 12.6** — GPU runtime on the A30s
- **Slurm** — job scheduling on the Falcon ARC cluster
- **torchvision** — CIFAR-10 dataset loading and image augmentation transforms

## Repository Contents

| File | Purpose |
|---|---|
| [`cifar10_ddp.py`](./cifar10_ddp.py) | Parallelized training script (the main deliverable) |
| [`cifar10.py`](./cifar10.py) | Original single-GPU baseline, for diff and reference |
| [`job.sh`](./job.sh) | Slurm submission script for the 2-GPU run |
| [`output.log`](./output.log) | Per-epoch log from the successful 2-GPU run |
| [`output_1gpu.log`](./output_1gpu.log) | Per-epoch log from the 1-GPU baseline |
| [`report.pdf`](./report.pdf) | Detailed write-up of DDP design, metric aggregation, and scaling analysis |

## Acknowledgements

Built collaboratively with Owen Tozier and Ethan Cao as a course project at
Virginia Tech.
