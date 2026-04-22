import torch
import numpy as np

from torch.nn import CrossEntropyLoss
from tqdm import tqdm

import time
import math
import os
import pandas as pd
import json

from dataclasses import dataclass, asdict, field
from typing import List, Dict



@dataclass
class Metrics:
    init_acc: float
    val_acc: float
    macs: int
    nparams: int
    model_size_mb: float
    latency: Dict = field(default_factory = Dict)
    train_config : str = None
    acc_prog : List[float] = None

@dataclass
class PruneMetrics(Metrics):
    prune_rate : float = 0.0
    speedup : float = 1.0

@dataclass
class ExperimentLog:
    """Handles logging experiment results"""
    name : str
    metrics : Metrics

    def to_dict(self) -> Dict:
        return asdict(self)
    def to_df(self) -> pd.DataFrame:
        return pd.DataFrame([m.to_dict() for m in self.metrics])
    def save_json(self, path : str):
        if not os.path.exists(path):
            os.makedirs(path)
        log_file = os.path.join(path, self.name + ".json") 
        with open(log_file, "w+") as f:
            json.dump(self.to_dict(), f, indent=2)

def latency_to_dict(mean_time, std_time):
    return {"mean" : mean_time,
            "std" : std_time}


def estimate_latency(model, input_size, device = "cpu", runs = 50):
    
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = np.zeros((runs, 1))

    model = model.eval().to(device)
    inp = torch.randn(*input_size, device=device)

    #Warmup
    for _ in range(50):
        model(inp)
        
    with torch.no_grad():  
        for k in range(runs):
            starter.record()
            _ = model(inp)
            ender.record()
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)
            timings[k] = curr_time
    
    mean_time = np.mean(timings)
    std_time = np.std(timings)
    return mean_time, std_time


def model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb


