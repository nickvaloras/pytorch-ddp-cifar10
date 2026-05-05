# CMDA3634-PR2
Team Members: Nick Valoras, Owen Tozier, Ethan Cao

## Contents
- [`report.pdf`](./report.pdf)
- [`cifar10_ddp.py`](./cifar10_ddp.py)
- [`job.sh`](./job.sh)
- [`output.log`](./output.log)
- [`output_1gpu.log`](./output_1gpu.log)
- [`ai_log.md`](./ai_log.md)

---

## Report

**The full write-up is available in [`report.pdf`](./report.pdf).**

## Objectives

- Understand the multi-process execution model underlying DDP and the process-group lifecycle.
- Partition data across workers correctly with `DistributedSampler`.
- Pin processes to GPUs and wrap the model with `DistributedDataParallel`.
- Synchronize loss, accuracy, and throughput across ranks with the right reduction op.
- Reason about real-world speedup and bottlenecks on two A30 GPUs (Amdahl's law in practice).

## Overview

Given [`cifar10.py`](./cifar10.py), a single-GPU PyTorch training script, The task was to parallelize it using PyTorch's `DistributedDataParallel` so it scales across multiple GPUs, benchmark it on two A30 GPUs, and reach validation accuracy ≥ 0.85 for two consecutive epochs.

The parallelized version we created: [`cifar10_ddp.py`](./cifar10_ddp.py).


## Objectives

- Understand the multi-process execution model underlying DDP and the process-group lifecycle.
- Partition data across workers correctly with `DistributedSampler`.
- Pin processes to GPUs and wrap the model with `DistributedDataParallel`.
- Synchronize loss, accuracy, and throughput across ranks with the right reduction op.
- Reason about real-world speedup and bottlenecks on two A30 GPUs (Amdahl's law in practice).

## Results

The raw data, cumulative training time to stopping criterion, throughput in images/sec, final validation accuracy, and the 1-GPU vs. 2-GPU comparison table are presented and discussed in [`report.pdf`](./report.pdf). The raw per-epoch logs are in [`output.log`](./output.log) and [`output_1gpu.log`](./output_1gpu.log).
