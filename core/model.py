import torch
import timm

import os


#autoimport model from TIMM library
def build_model(model_tag, num_classes, pretrained = False):
    #TODO: Fine-grained model search on TIMM
    model_timm = timm.list_models(model_tag + "*", pretrained = pretrained)[0]
    if not model_timm:
        raise ValueError(f"Model {model_tag} not found in timm")

    model = timm.create_model(model_timm, num_classes = num_classes)
    return model


def load_model(model_path):
    if not (os.path.exists(model_path) and os.path.splitext(model_path)[-1] in (".pt", ".pth")) :
            raise ValueError(f"Can't open file {model_path}: file doesn't exist or not a PyTorch model file")
    
    #Load entire model (pruned models change arch)
    model = torch.load(model_path, weights_only=False)
    return model
    

