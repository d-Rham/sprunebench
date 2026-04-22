
import torch
import torch_pruning as tp

from .train import train, TrainConfig
from .val import evaluate_model
from .metrics import estimate_latency, model_size, latency_to_dict, PruneMetrics

import copy
from functools import partial
from dataclasses import dataclass, asdict
import json
import pandas as pd

from typing import List, Dict

class PrunerFactory:
    _importance_crits = {"l1" : tp.importance.MagnitudeImportance(p=1, normalizer = None, group_reduction="first"),
                   "l2" : tp.importance.MagnitudeImportance(p=2, normalizer=None, group_reduction="first"),
                   "fpgm" : tp.importance.FPGMImportance(p=2),
                   "slim" : tp.importance.BNScaleImportance(group_reduction = "first"),
                   "group_slim" : tp.importance.BNScaleImportance(group_reduction="mean"),
                   "group_norm" : tp.importance.GroupMagnitudeImportance(p=1, group_reduction="mean"),
                   "taylor" : tp.importance.GroupTaylorImportance(),
                   "hessian" : tp.importance.GroupHessianImportance()
            }

    #NOTE: Base pruner covers most of the importance criteria with no specialisation
    #TODO: Add more pruners/importance-critera 
    
    @classmethod
    def get_pruner(model, prune_method, prune_cfg, reg=None):

        if prune_method in ["l1", "l2", "fpgm"]:
            importance = PrunerFactory._importance_crits[prune_method]    
            pruner = partial(tp.pruner.MagnitudePruner, importance = importance, **asdict(prune_cfg))
        elif prune_method == "group_norm":
            importance = PrunerFactory._importance_crits["group_norm"]
            pruner = partial(tp.pruner.GroupNormPruner, importance=importance, **asdict(prune_cfg))
        elif (prune_method in ["slim", "group_slim"]):
            importance = PrunerFactory._importance_crits[prune_method]
            group_lasso = True if prune_method == "group_slim" else False
            pruner = partial(tp.pruner.BNScalePruner, reg = reg, group_lasso = group_lasso, importance = importance, **asdict(prune_cfg))
        else:
            raise ValueError(f"Pruning method {prune_method} not found or not supported")
        return pruner

@dataclass
class PruneConfig:
    pruning_ratio : float = 0.0
    iterative_steps : int = 1
    global_pruning: bool = True
    isomorphic : bool = False
    ignored_layers: List[torch.nn.Module] = None

def prune(model,
          pruner,
          train_loader,
          method,
          n_batches = 5, #Number of batches for activation/optimization pruning
          device=None):
    """prune:   Performs a single pruning step"""    
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model.eval()
    model = model.to(device)

    #get reference to importance
    imp = pruner.importance

    if method == "hessian":
        for k, (imgs, labels) in enumerate(train_loader):
            if (k > n_batches):
                break
            imgs = imgs.to(device)
            #labels = labels.to(device)
            outs = model(imgs)

            loss = torch.nn.functional.cross_entropy(outs, labels, reduction = "none")
            imp.zero_grad()
            for l in loss:
                model.zero_grad()
                l.backward(retain_graph=True)
                imp.accumulate_grad(model)

    elif method == "taylor":
        for k, (imgs, labels) in enumerate(train_loader):
            if (k > prune_config.n_batches):
                break
            imgs = imgs.to(device)
            #labels = labels.to(device)
            outs = model(imgs)
                
            loss = torch.nn.functional.cross_entropy(outs, labels)
            loss.backward()
            
    pruner.step()

