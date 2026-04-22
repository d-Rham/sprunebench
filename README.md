# SPruneBench

A semi-comprehensive structured pruning benchmark code, using the TorchPruning framework, dedicated for deployment on Edge TPU platforms.

## Usage

Training and pruning runs can be launched by invoking `python run.py ...(parameters)`. 

### Configuration

The code relies on 2 kinds of config files, `registry.yaml` which contains information about the models and datasets used in the benchmark, and Training configurations, which provide hyperparameters for training/finetuning runs. Each run can use a different training configuration, but the registry should be the same. Adding a new model/dataset to the benchmark is done by appending to the registry.

Running the code in Training or pruning mode is simple, by specifying a mode, model and dataset, as well as the path to your hyperparameter/config file. 

`````bash
python run.py --mode train --model resnet34 --dataset cifar100 --train_config configs/myTrainConfig.yaml
`````

The Syntax in the config files should be strictly followed if you want to generate your own, and in general the parameter names at the top level, and in  `scheduler_cfg` and `optimizer_cfg` identical to input arguments of  `torch.data.Dataset` classes, `torch.optim.Optimizer` and `torch.optim.lr_scheduler` classes respectively.

**NOTE**: First thing to do before launching any kind of run, is to make sure all dependencies are installed and compatible, and then installing and specifying the path and parameters to datasets you'd like to use in `registry.yaml`. Automatic downloading of datasets is NOT yet supported.

###  Training Mode Parameters

> + `--model` : Selecting an initialized/pretrained model from the TIMM library
> + `--load_from`: Loading a model from disk (overrides the first parameter)
> + `--name` : Select a name for the training run (defaults to "exp")
> + `--save` : Path to save the results and trained model
> + `--train_config` : Path to training configuration
> + `--device` : Which device to use CPU/GPU, selected from "{cpu, cuda}"

## Pruning Mode Params

Pruning is done in accordance with the TorchPruning library, using high level pruners with appropriate parameter selection. To do pruning, you first select an importance criteria from the following supported methods:

+ L1 Magnitude
+ L2 Magnitude
+ FPGM
+ Network Slimming (BatchNorm Scale)
+ Group Network Slimming
+ Group L1 Magnitude
+ Taylor Expansion importance (Gradients)
+ Hessian importance (2nd order Gradients)

"Group" importance criteria just extend the original criteria to prune the entire Dependency Group (see TorchPruning) consistently.

For now 2 pruning modes are supported

+ `prune_by_rate()`: Prunes the model in one shot using the specified `--prune_rate` argument (between 0 and 1)
+ `prune_by_speedup()`: Progressively prunes the model in multiple small steps (at a resolution of 0.01 for now) until the desired `--speedup` is reached

Specifying a speedup uses the 2nd function by default, if no speedup is specified, pruning by rate is done.

Arguments: Same as the training mode, with the addition of the following arguments

> + `--method`: Specify an importance criteria for selecting which parameters to prune
> + `--prune_rate`: Specifies a pruning rate (0 to 1 float)
> + `--speedup`: Specifies a speedup (float > 1.0), overrides the prune_rate argument
> + `--is_global`: Choose whether to rank parameters globally or locally (layerwise), boolean argument.
> + `--isomorphic`:  Choose whether to use isomorphic pruning (Aggregating layers with similar weights distributions for ranking, proposed by the TorchPruning authors). Global pruning needs to be selected first
> + `--reg`: Regularization parameter needed for some Pruning methods (Batchnorm Scale), float, only needed if the corresponding method is selected

### Results

Results for both training and pruning modes are stored in a `Metrics` class, which is then saved in a json file with the experiment/run name and path. The following metrics are tracked:

| metric             | datatype        | description                                                  |
| ------------------ | --------------- | ------------------------------------------------------------ |
| name               | string          | Experiment name                                              |
| init_acc           | float           | Test accuracy before training                                |
| val_acc            | float           | Test accuracy after training                                 |
| macs               | float           | Number of MAC operations (in Billions)                       |
| nparams            | float           | Number of parameters in the model (in Millions)              |
| cpu.mean/cpu.std   | floats          | mean and std latency in your CPU, computed over 100 runs     |
| cuda.mean/cuda.std | floats          | mean and std latency in your CUDA GPU, computed over 100 runs |
| train_config       | string(for now) | Which training configuration was used for this experiment    |
| acc_prog           | List[float]     | Evolution of validation accuracy over training epochs (Useful for tracking performance) |

In addition to the preceding metrics, pruning runs include the following metrics

| metric     | datatype | description                                                  |
| ---------- | -------- | ------------------------------------------------------------ |
| prune_rate | float    | Empirical pruning ratio of the entire network, computed as \(1 - \frac{\text{new\_nparams}}{\text{orig\_nparams}}\) |
| speedup    | float    | Empirical speedup, computed as  \(\frac{\text{orig\_macs}}{\text{new\_macs}}\) |

## ToDo

TODOs are scattered in the code and will be gathered here eventually.