
import torch.optim as opt

import logging
from dataclasses import dataclass

class OptimizerFactory:
    """ Factory class to select optimizer at runtime from config string, a la tensorflow """

    _optimizers = {
            "sgd" : opt.SGD,
            "adam" : opt.Adam,
            "adamw" : opt.AdamW,
            "rmsprop" : opt.RMSprop
            }

    @classmethod
    def select(self, opt):
        if opt not in self._optimizers.keys():
            raise ValueError(f"OPT ERROR: Invalid or missing optimizer: {opt}"
                             f"Available Optimizers: {list(self._optimizers.keys())}")
        return self._optimizers[opt]



class SchedulerFactory:
    """Factory class to select and configure scheduler at runtime"""

    _schedulers = {
            "step" : opt.lr_scheduler.StepLR,
            "multistep" : opt.lr_scheduler.MultiStepLR,
            "exponential" : opt.lr_scheduler.ExponentialLR,
            "cosineannealing" : opt.lr_scheduler.CosineAnnealingLR,
            "cosineannealing_wr" : opt.lr_scheduler.CosineAnnealingWarmRestarts,
            "linear" : opt.lr_scheduler.LinearLR,
            }

    @classmethod
    def select(self, sched):
        if sched not in self._schedulers.keys():
            raise ValueError(f"OPT ERROR: Invalid or missing scheduler"
                             f"Available schedulers: {list(self._schedulers.keys())}")
        return self._schedulers[sched]
