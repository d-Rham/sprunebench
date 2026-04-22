import sys, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import torch_pruning as tp
import core
import core.train
import core.pruner

from core.val import evaluate_model
from core.pruner import PruneConfig
from core.pruner import prune, PrunerFactory
from core.model import load_model, build_model
from core.utils import parse_registry, parse_config
from core.dataset import get_dataset, val_split, get_dataloader
from core.train import train, TrainConfig
from core.metrics import Metrics, PruneMetrics, ExperimentLog
from core.metrics import estimate_latency, model_size, latency_to_dict
from core.draw import plot_train_history

import numpy as np
import math
import csv
import copy
import json
from dataclasses import asdict

#logging.basicConfig(level=logging.DEBUG, format=, datefmt='%a, %d %b %Y %H:%M:%S', filename='testgen.log', filemode='w')



parser = argparse.ArgumentParser()

#Basic params
parser.add_argument("--mode", type=str, required= True, choices = ["train","prune", "eval"])
parser.add_argument("--model", type=str, help="name of available model (Must be available in the TIMM library)")
parser.add_argument("--dataset", type=str, default=None, help="name of the  dataset (list of available datasets in registry)")
parser.add_argument("--load_from", default= None, type=str, help="Path to .pt model to load (overrides --model parameter)")
parser.add_argument("--name", type=str, default=None, help="Name of experimental run (for organization purposes)")
parser.add_argument("--save", default="results", help="Path to save the experiment data and model")

#Fine-tuning/training params
parser.add_argument("--train_config", type=str, help="Path to training config")
parser.add_argument("--device", type=str, default= "cpu", choices=["cpu", "cuda"], help="Choose which device to run on (CPU/GPU)")

#Pruning params
parser.add_argument("--method", type=str, choices=list(PrunerFactory._importance_crits.keys()), help="Choose pruning method")
parser.add_argument("--prune_rate", "-r", type=float, default = 0.5, help="target channel pruning ratio, default = 0.5")
parser.add_argument("--speedup", type=float, default = None, help="Target speedup for pruning")

#TODO: supporting iterative pruning
#parser.add_argument("--iter", default=False, help="Iterative pruning", action=argparse.BooleanOptionalAction)
#parser.add_argument("--stepsize",type=int, default = 0.01, help="Rate to prune for each iteration (determines stepsize)" )

parser.add_argument("--is_global","-g", default=False, action=argparse.BooleanOptionalAction, help="Rank parameters globally (Default layerwise)")
parser.add_argument("--isomorphic",default = False, action = argparse.BooleanOptionalAction, help="Rank parameters by layer statistics (only valid when global is set)" )
parser.add_argument("--reg", type=float, default = None, help="Regularization coefficient (Required by some pruning methods)")

#parser.add_argument("--no_ft", default=False, action=argparse.BooleanOptionalAction, help="Skip finetuning step, save raw pruned model")


args = parser.parse_args()


#****************************************************************************************
# Finetuning/training
#****************************************************************************************
def model_training(model, dataset, device="cpu"):
    
    model_name = os.path.basename(args.load_from).splitext()[0] if args.load_from else args.model
    experiment_name = "{}_{}_{}_{}".format(args.name, "training", model_name, args.dataset) 

    #Parse train config from provided path
    train_config = TrainConfig.from_file(args.train_config)
    
    train_ds = dataset.load("train") 
    test_ds = dataset.load("test")
    test_ds, val_ds = val_split(test_ds)

    train_loader = get_dataloader(train_ds, batch_size = train_config.batch_size, shuffle = True)
    val_loader = get_dataloader(val_ds, batch_size = train_config.batch_size, shuffle = True)
    test_loader = get_dataloader(test_ds, batch_size = train_config.batch_size, shuffle=True)
    print(f"Training model {model_name} on {args.dataset} using device: {device}")
            
    #Freeze base
   # for m in model.modules():
   #     if type(m) != torch.nn.Linear:
   #         for param in m.parameters():
   #             param.requires_grad = False
   #     else:
   #         for param in m.parameters():
   #             param.requires_grad = True


    history = train(model, train_loader, val_loader, train_config, device)
    _, test_acc = evaluate_model(model, test_loader)
    print(f"Model final test accuracy: {test_acc}%")

    example_input, _ = next(iter(val_loader))
    print(example_input.size())
    macs, nparams = tp.utils.count_ops_and_params(model, example_input.to(device))

    cpu_mean, cpu_std = estimate_latency(model, example_input.size(), device="cpu")
    cuda_mean, cuda_std = estimate_latency(model, example_input.size(), device="cuda")

    model_size_mb = model_size(model)

    metrics = Metrics(
                           init_acc = 0,
                           val_acc = test_acc,
                           macs = macs / 1e9, #GMacs
                           nparams = nparams / 1e6, #Million parameters
                           model_size_mb = model_size_mb,
                           latency = {"cpu" : latency_to_dict(cpu_mean, cpu_std),
                                      "cuda": latency_to_dict(cuda_mean, cuda_std)
                                      },
                           train_config = train_config.name,
                           acc_prog = history["val_acc"]
                           )

    
    print(json.dumps(metrics, indent=2))
    experiment_log = ExperimentLog(experiment_name, metrics)
    

    log_dir = os.path.join(args.save, experiment_name)
    experiment_log.save_json(log_dir) 

    #TODO: plot simple png on screen, user decides to save
   #plot_train_history(history, os.path.join(log_path, experiment_name + ".png"), experiment_name)

    model_path = os.path.join(log_dir, f"{experiment_name}.pth")
    model.zero_grad()
    torch.save(model, model_path)
   



#****************************************************************************************
# Pruning
#****************************************************************************************
def model_pruning(model, dataset, device="cpu"):
    model_name = os.path.basename(args.load_from).splitext()[0] if args.load_from else args.model
    experiment_name = "{}_{}_{}_{}_{}".format(args.name, "prune", model_name, args.dataset, args.method) 
    experiment_name += "_global" if args.is_global else "_local"
    experiment_name += "_isomorphic" if args.isomorphic else ""
    

    #Parse finetune config from provided path
    ft_config = TrainConfig.from_file(args.train_config)

    print(f"Pruning model {model_name} on dataset {args.dataset}:")
    print(f"Using method: {args.method} on device: {device}")
      

    #Set up pruning config
    train_ds = dataset.load("train") 
    test_ds = dataset.load("test")
    test_ds, val_ds = val_split(test_ds)

    train_loader = get_dataloader(train_ds, batch_size = ft_config.batch_size, shuffle = True)
    val_loader = get_dataloader(val_ds, batch_size = ft_config.batch_size, shuffle = True)
    test_loader = get_dataloader(test_ds, batch_size = ft_config.batch_size, shuffle=True)
    
    #Do not modify model in place, just in case
    prune_model = copy.deepcopy(model)
    for param in prune_model.parameters():
        param.requires_grad = True
    
    #TODO:Adapt this part to all task layers
    #Avoid pruning the classification layer
    ignored_layers = []
    for m in prune_model.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == dataset.num_classes:
                ignored_layers.append(m)

    prune_config = PruneConfig(
                               global_pruning = args.is_global,
                               isomorphic = args.isomorphic,
                               pruning_ratio = args.prune_rate,
                               iterative_steps = 1,
                               ignored_layers = ignored_layers
                               )
    
    #TODO:decouple ignored_layers from prune config so its serializable
    #Below is ugly but works for simple logging
    prune_config_dict = prune_config.__dict__
    prune_config_dict["ignored_layers"] = [m.__class__.__name__ for m in prune_config_dict["ignored_layers"]] 
    print(f"Pruning configuration: {json.dumps(prune_config_dict, indent=2)}")
    prune_params_str = ""
    if args.speedup is not None:
        prune_params_str = f"speed_{args.speedup}"
        print(f"Pruning to Speedup: {args.speedup}")
        speedup, rate, macs, nparams = prune_by_speedup(model, train_loader, prune_config, args.speedup, device)
    else:
        prune_params_str += f"rate_{args.prune_rate}"
        print(f"Pruning to Rate: {args.prune_rate}")
        speedup, rate, macs, nparams = prune_by_rate(model, train_loader, prune_config, device)


    #Post-pruning metrics
    example_inputs, _ = next(iter(train_loader))
    input_size = example_inputs[0:1].size()
    _, prune_acc = evaluate_model(model, test_loader, device)   
    cpu_mean, cpu_std = estimate_latency(prune_model, input_size, device="cpu")
    cuda_mean, cuda_std = estimate_latency(prune_model, input_size, "cuda")
    model_size_mb = model_size(prune_model)

    #Finetuning
    history = train(model, train_loader, val_loader, ft_config, device)
    _, finetune_acc = evaluate_model(model, test_loader, device)


    #NOTE: Final pruning ratio may not match the specified ratio, as we're explicitly avoiding pruning the final decision layers, which usually encode a significant portion of the parameters
    metrics = PruneMetrics(
            prune_rate = rate,
            speedup =  speedup,
            init_acc = prune_acc,
            val_acc = finetune_acc,
            macs = macs / 1e9, #Gmacs
            nparams = nparams / 1e6, #MParams
            model_size_mb = model_size_mb,
            latency  = {"cpu" : latency_to_dict(cpu_mean, cpu_std),
                         "cuda" : latency_to_dict(cuda_mean, cuda_std)},
            acc_prog = history["val_acc"],
            train_config = ft_config.__dict__)

    print(f"Metrics: {json.dumps(asdict(metrics), indent=2)}")

        
    log_dir = os.path.join(args.save, experiment_name)
    
    #add rate/speedup information
    prune_run_str = experiment_name + "_" + prune_params_str
    experiment_log = ExperimentLog(prune_run_str, metrics)
    experiment_log.save_json(log_dir) 

    #TODO: plot simple png on screen, user decides to save
   #plot_train_history(history, os.path.join(log_path, experiment_name + ".png"), experiment_name)

    model_path = os.path.join(log_dir, f"{prune_run_str}.pth")
    model.zero_grad()
    torch.save(model, model_path)


def prune_by_rate(model, train_loader, prune_config, device):       
    example_inputs, _ = next(iter(train_loader))
    example_inputs = example_inputs.to(device)
    model = model.to(device)

    input_size = example_inputs[0:1].size()
    
    #Original metrics (MAC operations and number of parameters)
    orig_macs, orig_nparams = tp.utils.count_ops_and_params(model, example_inputs)

    pruner_obj = PrunerFactory.get_pruner(args.method, prune_config, reg=args.reg)
    pruner = pruner_obj(model=model, example_inputs=example_inputs, ignored_layers=prune_config.ignored_layers)
    prune(model, pruner, train_loader, args.method, device=device)
    macs, nparams = tp.utils.count_ops_and_params(model, example_inputs) 
    curr_speedup = orig_macs / macs
    curr_rate = 1 - (nparams / orig_nparams)

    return curr_speedup, curr_rate, macs, nparams
    

def prune_by_speedup(model, train_loader, prune_config, speedup, device):       
    example_inputs, _ = next(iter(train_loader))
    example_inputs = example_inputs.to(device)
    model = model.to(device)
    input_size = example_inputs[0:1].size()
    
    #Original metrics
    orig_macs, orig_nparams = tp.utils.count_ops_and_params(model, example_inputs)

    #TODO: User specified pruning resolution for progressive speedup pruning
    prune_config.iterative_steps = 100

    #Get and initialize pruner
    pruner_obj = PrunerFactory.get_pruner(args.method, prune_config, reg=args.reg)
    pruner = pruner_obj(model=model, example_inputs=example_inputs, ignored_layers=prune_config.ignored_layers)
    
    #Progressively pruning by specificied resolution untill speedup achieved
    curr_speedup = 1.0
    while(curr_speedup < speedup):
        prune(model, pruner, train_loader, args.method, device=device)
        macs, nparams = tp.utils.count_ops_and_params(model, example_inputs) 
        curr_speedup = orig_macs / macs     
    curr_rate = 1 - (nparams / orig_nparams)
    return curr_speedup, curr_rate, macs, nparams 
    

def main():
    
    dataset_tag = args.dataset
    model_tag = args.model

    if args.device == "cuda" and not torch.cuda.is_available():
        raise Exception("CUDA is not available for this version of PyTorch, please fix your Torch config, GPU drivers, or use CPU")

    
    reg = parse_registry("./configs/registry.yaml")
    datasets = reg["datasets"]
    models = reg["models"]
    if dataset_tag not in datasets:
        raise ValueError(f"Error: Unknown dataset {dataset_tag}, if using custom dataset add it to registry file and provide loading functions")
    
    dataset_config = datasets[dataset_tag]
    print(dataset_config)
    dataset = get_dataset(dataset_tag, dataset_config)  
    
    num_classes = dataset.num_classes
    #This assumes user is loading a compatible model (num of outputs vs num classes)
    if args.load_from: 
        model = load_model(args.load_from)
        
    else:
        if model_tag not in models:
            raise ValueError(f"Error: Unknown model {model_tag}, if using custom model add it to registry file and provide loading functionality, else use --load_from")
        model = build_model(model_tag, num_classes, pretrained = True)
    
    model = model.to("cpu")
   
    if args.mode == "train":
       model_training(model, dataset, args.device) 
        
    elif args.mode == "prune":
      model_pruning(model, dataset, args.device)
        

if __name__ == "__main__":
    main()
