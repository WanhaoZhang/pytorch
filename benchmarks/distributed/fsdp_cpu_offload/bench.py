"""FSDP2 CPU offload, with a stock control and an opt-in device accumulator."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

root = Path(__file__).resolve().parent

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_collectives as fc
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Linear(dim, dim * 4)
        self.down = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return x + self.down(torch.nn.functional.silu(self.up(x))) * 0.1


class LlamaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        dim, hidden = 2048, 5632
        self.attn_norm = nn.RMSNorm(dim)
        self.ffn_norm = nn.RMSNorm(dim)
        self.q, self.k, self.v, self.out = (
            nn.Linear(dim, dim, bias=False) for _ in range(4)
        )
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        n = self.attn_norm(x)
        q, k, v = (
            proj(n).reshape(n.shape[0], 16, 128).transpose(0, 1).unsqueeze(0)
            for proj in (self.q, self.k, self.v)
        )
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.squeeze(0).transpose(0, 1).reshape_as(x))
        n = self.ffn_norm(x)
        return x + self.down(torch.nn.functional.silu(self.gate(n)) * self.up(n))


def digest(tensor):
    local = tensor.detach().contiguous()
    assert local.device.type == "cpu" and local.isfinite().all()
    return hashlib.sha256(local.numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--llama", action="store_true")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=262144)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--gas", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--modes", nargs="+", default=["base", "device"])
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--no-pin", action="store_true")
    parser.add_argument("--strided-grad", action="store_true")
    parser.add_argument("--hook", action="store_true")
    parser.add_argument("--deferred", action="store_true")
    parser.add_argument("--natural-step", action="store_true")
    parser.add_argument("--device", choices=["npu", "cuda"], default="npu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    api = getattr(torch, args.device)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(args.device, rank)
    api.set_device(device)
    dist.init_process_group("hccl" if args.device == "npu" else "nccl")
    mesh = init_device_mesh(args.device, (dist.get_world_size(),))
    counter = {"calls": 0, "elements": 0, "cpu_staged": 0}
    if hasattr(fc, "_accumulate_offloaded_grad"):
        original = fc._accumulate_offloaded_grad

        def measured(host, incoming, chunk_size):
            if mode == "pinned-cpu":
                staged = torch.empty_like(host, pin_memory=True)
                staged.copy_(incoming, non_blocking=True)
                api.current_stream().synchronize()
                host.add_(staged)
                counter["cpu_staged"] += 1
                return
            counter["calls"] += 1
            counter["elements"] += host.numel()
            return original(host, incoming, chunk_size)

        fc._accumulate_offloaded_grad = measured
    result_dir = root / "results"
    result_dir.mkdir(exist_ok=True)
    out = result_dir / f"{args.label}-rank{rank}.jsonl"
    with out.open("x") as log:

        def write(row):
            print(json.dumps(row), file=log, flush=True)

        write(
            {
                "torch": torch.__version__,
                "backend": dist.get_backend(),
                "rank": rank,
                "world": dist.get_world_size(),
                "config": vars(args),
                "module": fc.__file__,
            }
        )
        for trial in range(args.rounds):
            for mode in args.modes if trial % 2 == 0 else args.modes[::-1]:
                torch.manual_seed(20261202)
                if args.llama:
                    assert args.dim == 2048 and args.layers == 16
                    model = nn.Sequential(
                        *(checkpoint_wrapper(LlamaBlock()) for _ in range(16)),
                        nn.RMSNorm(2048),
                    )
                else:
                    model = nn.Sequential(
                        *(Block(args.dim) for _ in range(args.layers))
                    )
                param_count = sum(p.numel() for p in model.parameters())
                kwargs = (
                    {}
                    if mode == "base"
                    else {"grad_accumulation_chunk_size": args.chunk}
                )
                policy = CPUOffloadPolicy(pin_memory=not args.no_pin, **kwargs)
                mp = MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16, reduce_dtype=torch.float32
                )
                for module in [*model, model]:
                    fully_shard(module, mesh=mesh, mp_policy=mp, offload_policy=policy)
                opt = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)
                hook_data = []
                if args.hook:
                    for p in model.parameters():
                        p.register_post_accumulate_grad_hook(
                            lambda param: hook_data.append(
                                digest(param.grad.to_local())
                            )
                        )
                for gas in args.gas:
                    for step in range(args.warmup + 1):
                        opt.zero_grad(set_to_none=True)
                        torch.manual_seed(100 + rank)
                        inputs = [
                            torch.randn(
                                args.tokens,
                                args.dim,
                                device=device,
                                dtype=torch.bfloat16,
                            )
                            for _ in range(gas)
                        ]
                        dist.barrier()
                        api.synchronize()
                        api.reset_peak_memory_stats()
                        step_start = time.perf_counter()
                        rows = []
                        for mb, x in enumerate(inputs):
                            if args.strided_grad and mb == 1:
                                for param in model.parameters():
                                    local = param.grad.to_local()
                                    if local.ndim == 2:
                                        host = torch.empty(
                                            (local.shape[1], local.shape[0]),
                                            pin_memory=True,
                                            dtype=local.dtype,
                                        ).t()
                                        host.copy_(local)
                                        param.grad._local_tensor = host
                            if args.deferred:
                                model.set_is_last_backward(mb + 1 == gas)
                            loss = model(x).float().square().mean() / gas
                            if not args.natural_step and not args.deferred:
                                api.synchronize()
                            before = counter.copy()
                            start = time.perf_counter()
                            loss.backward()
                            returned = time.perf_counter()
                            check_now = args.checks and (
                                not args.deferred or mb + 1 == gas
                            )
                            if check_now:
                                # Read CPU storage on backward return before a
                                # device synchronize could mask a missing wait.
                                grad_digests = [
                                    digest(p.grad.to_local())
                                    for p in model.parameters()
                                ]
                            # For a non-final backward leave DMA in flight until
                            # the next FSDP2 invocation (correctness mode only).
                            if not args.natural_step and (
                                not args.deferred or mb + 1 == gas
                            ):
                                api.synchronize()
                            end = time.perf_counter()
                            row = dict(
                                host_ms=(returned - start) * 1000,
                                wall_ms=(end - start) * 1000,
                                device_adds=counter["calls"] - before["calls"],
                                cpu_staged=counter["cpu_staged"] - before["cpu_staged"],
                                elements=counter["elements"] - before["elements"],
                            )
                            if check_now:
                                row["grads"] = grad_digests
                                row["pinned"] = [
                                    p.grad.to_local().is_pinned()
                                    for p in model.parameters()
                                ]
                                row["loss"] = loss.item()
                            rows.append(row)
                        peak = api.max_memory_allocated()
                        opt.step()
                        api.synchronize()
                        step_ms = (time.perf_counter() - step_start) * 1000
                        if step == args.warmup:
                            record = dict(
                                trial=trial,
                                mode=mode,
                                gas=gas,
                                mb=rows,
                                peak=peak,
                                step_ms=step_ms,
                                params=param_count,
                            )
                            if args.checks:
                                record.update(
                                    weights=[
                                        digest(p.to_local()) for p in model.parameters()
                                    ],
                                    hooks=list(hook_data),
                                )
                            write(record)
                            if rank == 0:
                                print(
                                    f"{args.label} {trial} {mode} GAS{gas}: "
                                    f"{[round(v['wall_ms'], 1) for v in rows]} ms; "
                                    f"{sum(v['device_adds'] for v in rows)} device adds",
                                    flush=True,
                                )
                        hook_data.clear()
                del model, opt, module, inputs, x, loss
                api.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
