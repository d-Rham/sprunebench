import torch
import numpy as np

from torch.nn import CrossEntropyLoss
from tqdm import tqdm

import time
import math
import os

def evaluate_model(model, data_loader, device=None, verbose=True):
  
   if device is None:
       device = "cuda" if torch.cuda.is_available() else "cpu"
    
   criterion = CrossEntropyLoss(reduction = "sum")
   model.to(device).eval() 
   total, correct = 0, 0
   loss = 0.0
   
   
   tracked_loader = tqdm(data_loader, desc="Evaluating...", unit="batches") if verbose else data_loader
   with torch.no_grad():
       for data in tracked_loader:
           imgs, labels = data
           imgs, labels = imgs.to(device), labels.to(device)
           
           logits = model(imgs)
           outputs = torch.nn.functional.softmax(logits, dim = 1)
           
           #loss += torch.nn.functional.cross_entropy(outputs, labels, reduction="sum").item()
           loss += criterion(logits, labels).item()
           total += labels.size()[0]
           correct += (torch.argmax(outputs, 1) == torch.argmax(labels, 1)).sum().item()
           
           torch.cuda.empty_cache()
   acc = 100 * correct / total
   loss = loss / total
   return loss, acc


