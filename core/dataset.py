
import torch
import os
from torchvision.transforms import v2 as T
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder
from torchvision.transforms import AutoAugmentPolicy
import numpy as np
from tqdm import tqdm


#TODO: add extra kwargs for dataset specific init
class BaseDataset:
    """Container for dataset parameters 

    meant to be inherited for specific datasets, or used with from_dict on a custom dataset
    dtype should be float32 or uint8 (for TFLite models)"""
    def __init__(self, name, root, num_classes, imsize, norm_mean=0, norm_std=1, dtype = torch.float32):
        self.name = name
        self.root = root
        self.num_classes = num_classes
        self.imsize = imsize
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.dtype = dtype
   
    def get_transform(self, option, dtype=torch.float32):
        if(option not in ["train", "test"]):
            raise ValueError(f"DATASET ERROR: Expected 'train' or 'test' dataset option, got {option}")

        base_transforms = [T.ToImage(),
                           T.Resize(self.imsize, antialias=True),
                           T.ToDtype(self.dtype, scale=True)]
        #NOTE: data augmentations are applied to training and post-pruning finetuning
        # The extent to which these augs modify outcome in post-pruning finetuning is undetermined
        data_augmentations = [T.RandomResizedCrop(self.imsize),
                             T.RandomCrop(self.imsize, padding=4),
                             T.RandomRotation(15),
                             T.RandomHorizontalFlip(),
                             T.ColorJitter(brightness=0.4, contrast = 0.4, saturation = 0.4)]
        normalization = [T.Normalize(self.norm_mean, self.norm_std)]
    
        transforms = base_transforms
        if (option == "train"):
            transforms += data_augmentations
        if dtype in [torch.float32, torch.float64, np.float32, np.float64]:
            transforms += normalization
        
        return T.Compose(transforms)


    
    def get_label_transform(self):
        return lambda x : np.eye(self.num_classes)[x]

    def load(self, option):
        if(option not in ["train", "test"]):
            raise ValueError(f"DATASET ERROR: Expected 'train' or 'test' dataset option, got {option}")
        return self._parse_dataset(option)
    
    def _parse_dataset(self, mode):
        raise NotImplementedError

    @classmethod
    def from_dict(self, dct, dtype = torch.float32):
        return BaseDatasetConfig(name = dct["name"],
                                 root = dct["root"],
                                 num_classes = dct["num_classes"],
                                 imsize = dct["imsize"],
                                 norm_mean = dct["norm_mean"],
                                 norm_std = dct["norm_std"],
                                 dtype = dtype
                                 )
    

class CIFAR10Dataset(BaseDataset):
    """ CIFAR10 container

    Manual downloading of the dataset is needed
        
    """
    def __init__(self, root, norm_mean, norm_std, num_classes = 10, imsize = 32, dtype=torch.float32):
            super().__init__("cifar10", root, num_classes, imsize, norm_mean, norm_std, dtype)
        
    def _parse_dataset(self, mode):
            train = True if mode == "train" else False   
            return CIFAR10(self.root,
                           train,
                           self.get_transform(mode),
                           self.get_label_transform(),
                           download = True)


class CIFAR100Dataset(BaseDataset):
        def __init__(self, root, norm_mean, norm_std, num_classes = 100, imsize = 32, dtype=torch.float32):
            super().__init__("cifar100", root, num_classes, imsize, norm_mean, norm_std, dtype)
        
        def _parse_dataset(self, mode):
            train = True if mode == "train" else False   
            return CIFAR100(self.root,
                           train,
                           self.get_transform(mode),
                           self.get_label_transform(),
                           download = False)

class ImagenetteDataset(BaseDataset):
        def __init__(self, root, norm_mean, norm_std, num_classes = 10, imsize = 128, dtype=torch.float32):
            super().__init__("imagenette", root, num_classes, imsize, norm_mean, norm_std, dtype)
        
        def _parse_dataset(self, mode):
            if mode == "train":
                path = os.path.join(self.root, "train")
            else:
                path = os.path.join(self.root, "val")
            return ImageFolder(path,
                              self.get_transform(mode),
                              self.get_label_transform())


class UserDataset(BaseDataset):
    def __init__(self, name, root, num_classes, imsize, norm_mean=0, norm_std=1, dtype=torch.float32):
        super().__init__(name, root, num_classes, imsize, norm_mean, norm_std, dtype)
    def _parse_dataset(self, option):
        if option == "train":
            path = os.path.join(self.root, "train")
        else:
            path = os.path.join(self.root, "test")
        return ImageFolder(path,
                           self.get_transform(option),
                           self.get_label_transform())


DATASETS = {"cifar10" : CIFAR10Dataset,
            "cifar100" : CIFAR100Dataset,
            "imagenette": ImagenetteDataset}



def get_dataset(name, configs):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    dataset_config = DATASETS[name](**configs)
    return dataset_config

def val_split(dataset):
    full_dataset, val_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
    return full_dataset, val_dataset

def get_dataloader(dataset, batch_size, shuffle):
    return torch.utils.data.DataLoader(dataset, batch_size, shuffle)




