import sys, os

from conversion.lite_utils import torch_to_lite_edge, test_lite_model

from core.dataset import get_dataset, val_split, get_dataloader
from core.val import evaluate_model

import argparse
import torch
import numpy as np
import math
import csv
import copy
import json
import yaml


parser = argparse.ArgumentParser()

#Basic params
#parser.add_argument("--mode", type=str, , default ="convert", required= True, choices = ["convert","test"])
parser.add_argument("--model", type=str, help="Path to model to convert")
parser.add_argument("--save", default=".", type=str, help="Save path for converted model")
parser.add_argument("--dataset", type=str, default=None, help="name of the  dataset (list of available datasets in registry)")
parser.add_argument("--batch_size", default=16, type=int, help="Batch size for calibration and testing")
parser.add_argument("--test", help="Test the model after conversion")


def parse_registry(reg_path):
    """Parses yaml registry file for dataset information"""
    if not (os.path.exists(reg_path) or (os.path.splitext(reg_file)[-1] == ".yaml")):
        raise ValueError(f"Error: {reg_path} does not exist or is not a yaml file")
    reg = yaml.safe_load(open(reg_path))
    return reg



def main():
    args = parser.parse_args()
    dataset_tag = args.dataset

    model_name = os.path.splitext(args.model)[0].split("/")[-1]
    save_path = os.path.join(args.save, model_name + ".tflite")
    
    reg = parse_registry("configs/registry.yaml")
    
    dataset_tag = args.dataset
    
    reg = parse_registry("./configs/registry.yaml")
    
    datasets = reg["datasets"]
    if dataset_tag not in datasets:
        raise ValueError(f"Error: Unknown dataset {dataset_tag}, if using custom dataset add it to registry file and provide loading functions")
    
    dataset_config = datasets[dataset_tag]
    print(dataset_config)
    dataset = get_dataset(dataset_tag, dataset_config).load("train")
    data_loader = get_dataloader(dataset, batch_size = args.batch_size, shuffle = True)
     

    print(f"Converting model {model_name}...")
    model = torch.load(args.model, weights_only=False)
    model.to("cpu")
    lite_model = torch_to_lite_edge(model, data_loader)
        
    if(args.test):
        print(f"Evaluating model {model_name}...")
        #Seperate uint8 dataset for testing, no normalization
        dataset_int8 = get_dataset(dataset_tag, dataset_config, dtype=torch.uint8).load("train")
        data_loader_int8 = get_dataloader(dataset_int8, batch_size = args.batch_size, shuffle = True)
        lite_model_acc = test_lite_model(lite_model, data_loader_int8) 
        print(f"Quantized model accuracy: {test_lite_model(lite_model, int_loader):.2f}")
    
    lite_model.export(save_path)
    print(f"Saving converted model to {save_path}")

if __name__ == "__main__":
    main()



