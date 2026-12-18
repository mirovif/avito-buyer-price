"""Atomic epoch checkpoints with optimizer, schedule, sampler and RNG state."""

from pathlib import Path
import numpy as np
import torch


def save_progress(path,model,optimizer,scheduler,epoch,packs,history,signature,device):
    state = np.random.get_state()
    payload = {"model":model.state_dict(),"optimizer":optimizer.state_dict(),
               "scheduler":scheduler.state_dict(),"epoch":epoch,
               "packs":[np.asarray(pack).tolist() for pack in packs],"history":history,
               "signature":signature,"torch_rng":torch.get_rng_state(),
               "cuda_rng":torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None,
               "numpy_rng":{"name":state[0],"keys":state[1].tolist(),"position":state[2],
                            "has_gauss":state[3],"cached_gaussian":state[4]}}
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(payload,temporary)
    temporary.replace(path)


def load_progress(path,model,optimizer,scheduler,signature,device):
    # Keep Adam step counters on CPU; optimizer.load_state_dict moves moments
    # to the parameters' device while preserving the optimizer's step policy.
    payload = torch.load(path,map_location="cpu",weights_only=True)
    if payload["signature"]!=signature:
        raise ValueError("Training checkpoint belongs to a different configuration")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    torch.set_rng_state(payload["torch_rng"].cpu())
    if payload["cuda_rng"] is not None:
        torch.cuda.set_rng_state(payload["cuda_rng"].cpu(),device)
    state = payload["numpy_rng"]
    np.random.set_state((state["name"],np.array(state["keys"],dtype=np.uint32),
                         state["position"],state["has_gauss"],state["cached_gaussian"]))
    return payload["epoch"],[np.array(pack,dtype=int) for pack in payload["packs"]],payload["history"]
