"""Custom RSL-RL model and algorithm extensions for X2Studio tasks."""

from .multi_task_ppo import AuxVelActorModel, DualTaskCriticModel, MultiTaskAuxPPO

__all__ = [
    "AuxVelActorModel",
    "DualTaskCriticModel",
    "MultiTaskAuxPPO",
]
