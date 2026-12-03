"""Registration shim that makes CerviTextSegTrainer discoverable by nnU-Net."""

from cervitextseg.training.trainer import CerviTextSegTrainer

__all__ = ["CerviTextSegTrainer"]
