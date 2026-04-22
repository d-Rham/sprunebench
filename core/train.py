import os
import torch
import numpy as np
from torchmetrics.classification import MulticlassAccuracy
from torch.nn import CrossEntropyLoss

import json
from tqdm import tqdm
import yaml
import logging
from dataclasses import dataclass, asdict

from .utils import parse_config
from .val import evaluate_model
from .optim import OptimizerFactory, SchedulerFactory

class TrainConfig: 
    """
    TrainConfig: Store training configuration in one struct, buildable from config file
    """

    def __init__(self, name, epochs, batch_size, optimizer_cfg, scheduler_cfg = None):
        self.name: str = name
        self.epochs : int = epochs
        self.batch_size : int =  batch_size

        #NOTE: config values are filled from train config file
        #they follow an implicit convention which can be seen in the default config files
        # all values in the cfg: field must be valid parameters for the torch optimizer/scheduler class
        self.optimizer_cfg: Dict[str, Any] = optimizer_cfg 
        self.scheduler_cfg: Dict[str, Any] = scheduler_cfg
    
    @classmethod
    def from_file(self, cfg_path):
        cfg_dict = parse_config(cfg_path)
        return TrainConfig(**cfg_dict)

    def get_optimizer(self, model_params):
        optimizer = OptimizerFactory.select(self.optimizer_cfg["name"])
        return optimizer(model_params, **self.optimizer_cfg["cfg"])

    def get_scheduler(self, optimizer):
        if self.scheduler_cfg is None:
            return None

        scheduler = SchedulerFactory.select(self.scheduler_cfg["name"])
        return scheduler(optimizer, **self.scheduler_cfg["cfg"])



def train(model, train_loader, val_loader, train_config, device=None, ckpt=None, ckpt_path = None):
    
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    epochs = train_config.epochs
    criterion = CrossEntropyLoss(reduction = "sum")
    
    optimizer = train_config.get_optimizer(model.parameters())
    scheduler = train_config.get_scheduler(optimizer)
    
    def _step_scheduler():
        """tiny wrapper to step scheduler (or not)"""
        if scheduler is None:
            return
        scheduler.step()
        return
   
    print(f"Training with parameters:\n parameters: {json.dumps(train_config.__dict__, indent=2)}")


    history = {"loss" : [0] * epochs,
               "acc" :[0] * epochs,
               "val_loss" : [0] * epochs,
               "val_acc" : [0] * epochs}
    
    model = model.train().to(device)
    for epoch in range(epochs):
        correct, total = 0, 0
        train_loss = 0.0
        
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit=f" batches ({train_config.batch_size})"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad() 
            outs = model(x)
            loss = criterion(outs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            total += y.size()[0]
            correct += (torch.argmax(outs, 1) == torch.argmax(y, 1)).sum().item()

        _step_scheduler()
        best_acc = -1                    
        acc = 100 * correct/total
        train_loss = train_loss / total
        
        val_loss, val_acc = evaluate_model(model, val_loader, device, verbose=False)
        
        if ckpt == "best":
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model, os.path.join(ckpt_path, train_config.name + "_best.pth"))
        
        history["loss"][epoch], history["acc"][epoch], history["val_loss"][epoch], history["val_acc"][epoch] = train_loss, acc, val_loss, val_acc
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{epochs}: loss={train_loss:.4f}, acc={acc:.2f}, val_loss= {val_loss:.4f}, val_acc= {val_acc:.4f}, current LR: {current_lr} ")
        torch.cuda.empty_cache()
    del optimizer

    

    return history
