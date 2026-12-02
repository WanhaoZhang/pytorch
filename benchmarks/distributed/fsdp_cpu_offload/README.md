# FSDP2 CPU offload accumulation benchmark

Companion experiment for [PyTorch issue 207267](https://github.com/pytorch/pytorch/issues/207267). The implementation is [this commit](https://github.com/WanhaoZhang/pytorch/commit/5c2562ad5f89dc8534c6e776a465bb01e643d256). Run with a PyTorch installation that includes the change. To measure an unmodified installation, pass `--modes base`.

The benchmark calls `fully_shard` separately on each layer and the root. Every microbatch reduces and offloads its gradients. Each optimizer step consumes a newly generated sequence of rank-specific inputs and runs SGD on CPU. The Llama-style synthetic workload uses checkpointing, causal SDPA, RMSNorm and SwiGLU; inputs are hidden states. It uses 822,151,168 parameters across 145 tensors. FP32 parameters and gradients use BF16 for forward/backward computation.

```sh
cd benchmarks/distributed/fsdp_cpu_offload
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=8 bench.py \
  --device cuda --label llama8 --llama --dim 2048 --layers 16 --tokens 512 \
  --chunk 1048576 --rounds 3 --warmup 1 --gas 1 2 4 --modes base device --natural-step
python summarize.py llama8
```

Use `--device npu` on Ascend with torch-npu installed and eight visible devices. Choose a fresh label for each run. `--chunk` counts elements, so 1,048,576 FP32 elements occupy 4 MiB. One warmup optimizer step precedes each measured step. Rounds alternate the variant order. The summary takes the slowest rank for each complete step, then the median across rounds. With `--natural-step`, per-backward timers measure host return and the entire step ends with accelerator synchronization. Omit this flag to synchronize around individual backwards. `--checks` hashes CPU gradients immediately on backward return and weights after the optimizer step; use a separate run for checks.

| A3, eight ranks | Stock step | Device accumulation step | Peak allocated, stock / device |
| ---: | ---: | ---: | ---: |
| GAS 1 | 244.39 ms | 242.91 ms | 628.57 / 628.57 MiB |
| GAS 2 | 544.04 ms | 392.88 ms | 630.57 / 630.57 MiB |
| GAS 4 | 1160.69 ms | 730.52 ms | 634.57 / 634.57 MiB |

The Ascend measurements used torch-npu 2.10, CANN 9.1.0-beta.3 and a process-local backport of the changed FSDP2 Python branch. Later microbatches transferred an additional 392.03 MiB per rank. Separate GAS 2 and 4 runs compared gradients, losses and updated weights bitwise across all ranks. CUDA measurements are open.

The MLP variant defaults to `--llama` disabled. To compare ordinary accumulation, synchronous pinned D2H staging plus CPU addition, and device addition, run with `--dim 1536 --layers 8 --tokens 128 --chunk 262144 --rounds 5 --warmup 1 --gas 1 2 4 --modes base pinned-cpu device --natural-step`. The three GAS4 medians were 229.56, 212.51 and 161.04 ms on the same A3 host. The `pinned-cpu` control performs its add on the autograd thread.
