"""Intra-node NCCL bandwidth: all_reduce, all_gather, broadcast and point-to-point, 1 MiB - 4 GiB, bf16.
Separates link speed from NeMo's own overhead in the weight-sync term (NeMo measured 15-80 GB/s effective).
Run via nccl_bw.sh (torchrun). Prints a table on rank 0 and appends JSON lines to $OUT."""
import json, os, time
import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
OUT = os.environ.get("OUT", "/workspace/runs/nccl/nccl_bw.jsonl")
SIZES = [2 ** k for k in (20, 24, 26, 28, 30, 32)]            # bytes
BUS = {"all_reduce": 2 * (world - 1) / world, "all_gather": (world - 1) / world, "broadcast": 1.0, "p2p": 1.0}

def bench(op, nbytes):
    x = torch.ones(nbytes // 2, dtype=torch.bfloat16, device="cuda")
    if op == "all_gather":
        shard = x[: x.numel() // world]
        out = torch.empty(shard.numel() * world, dtype=torch.bfloat16, device="cuda")
    def once():
        if op == "all_reduce":
            dist.all_reduce(x)
        elif op == "broadcast":
            dist.broadcast(x, 0)
        elif op == "all_gather":
            dist.all_gather_into_tensor(out, shard)
        elif op == "p2p":                       # rank 0 -> last rank, everyone else idle
            if rank == 0:
                dist.send(x, world - 1)
            elif rank == world - 1:
                dist.recv(x, 0)
    iters = 20 if nbytes <= 2 ** 26 else (8 if nbytes <= 2 ** 30 else 3)
    for _ in range(2):
        once()
    torch.cuda.synchronize(); dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        once()
    torch.cuda.synchronize(); dist.barrier()
    return (time.perf_counter() - t0) / iters

if rank == 0:
    print(f"world {world}: {torch.cuda.get_device_name()}  (GB/s; bus = alg x NCCL bus factor)")
    print(f"{'op':<11}{'size':>9}{'ms':>10}{'alg GB/s':>10}{'bus GB/s':>10}")
for op in ("all_reduce", "all_gather", "broadcast", "p2p"):
    for b in SIZES:
        t = bench(op, b)
        if rank == 0:
            alg = b / t / 1e9
            row = dict(op=op, world=world, bytes=b, s=t, alg_gbps=alg, bus_gbps=alg * BUS[op])
            print(f"{op:<11}{b / 2**20:>7.0f}Mi{t * 1e3:>10.2f}{alg:>10.1f}{alg * BUS[op]:>10.1f}")
            with open(OUT, "a") as f:
                f.write(json.dumps(row) + "\n")
dist.destroy_process_group()
