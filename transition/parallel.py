"""Training on several GPUs: one process per GPU under torchrun, each on its own part of the batch."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

EVALUATION = timedelta(hours=2)  # the other processes wait this long for the first one's evaluation


def setup(device):
    """(world, rank, device, is_cuda, is_main) for one process; under torchrun, one per GPU."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl" if device == "cuda" else "gloo", timeout=EVALUATION)
    dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}" if device == "cuda" else device)
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return world, rank, dev, cuda, rank == 0


def finish(world):
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def agree(stop, world, dev):
    """Whether any process was asked to stop, so all stop at the same step."""
    if world == 1:
        return stop
    flag = torch.tensor(float(stop), device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def average(tensors, world):
    """Replace each tensor with its mean over the processes, in one exchange."""
    if world == 1:
        return
    tensors = list(tensors)
    flat = torch.cat([t.detach().reshape(-1).float() for t in tensors])
    dist.all_reduce(flat)
    flat /= world
    for t, x in zip(tensors, flat.split([t.numel() for t in tensors]), strict=True):
        t.copy_(x.view_as(t))


def share(value, world):
    """The first process's value (tensors on the CPU, or anything that pickles) on every process."""
    if world == 1:
        return value
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]
