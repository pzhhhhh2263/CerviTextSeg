"""
Loss functions for CerviTextSeg training.

This module implements loss functions for text-prompted segmentation,
including Dice loss, BCE loss, and combined losses with deep supervision.
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.

    Computes the Dice loss: 1 - (2*intersection + smooth) / (sum1 + sum2 + smooth)
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            pred: Predicted logits of shape (B, N, D, H, W) where N is number of prompts
            target: Ground truth of shape (B, N, D, H, W)

        Returns:
            Dice loss scalar
        """
        # Apply sigmoid to convert logits to probabilities
        pred = torch.sigmoid(pred)

        # Flatten spatial dimensions: (B, N, D*H*W)
        pred_flat = pred.flatten(2)
        target_flat = target.flatten(2)

        # Compute per-sample per-prompt Dice
        intersection = (pred_flat * target_flat).sum(dim=-1)
        union = pred_flat.sum(dim=-1) + target_flat.sum(dim=-1)
        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        # Average over batch and prompts
        return (1. - dice).mean()


class CombinedLoss(nn.Module):
    """
    Combined Dice + BCE loss for binary segmentation.

    Uses sigmoid activation (not softmax), suitable for CerviTextSeg's
    per-prompt binary segmentation output.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        dice_smooth: float = 1e-5,
        pos_weight: Optional[float] = None
    ):
        super().__init__()
        self.dice_loss = DiceLoss(smooth=dice_smooth)
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.pos_weight_val = pos_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            pred: Predicted logits of shape (B, N, D, H, W)
            target: Ground truth of shape (B, N, D, H, W), float

        Returns:
            Scalar loss value
        """
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target.float())
        return self.dice_weight * dice + self.bce_weight * bce


class CerviTextSegLoss(nn.Module):
    """
    CerviTextSeg loss with deep supervision support.

    When deep supervision is enabled, the model outputs a list of predictions
    at different scales. This loss weights and sums them.
    Returns a scalar tensor (compatible with nnUNet's training loop).
    """

    def __init__(
        self,
        base_loss: nn.Module,
        deep_supervision_weights: Optional[List[float]] = None
    ):
        super().__init__()
        self.base_loss = base_loss
        self.deep_supervision_weights = deep_supervision_weights

    def forward(
        self,
        pred: Union[torch.Tensor, List[torch.Tensor]],
        target: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Compute loss with optional deep supervision.

        Args:
            pred: Single tensor (B, N, D, H, W) or list of tensors for deep supervision
            target: Ground truth (B, N, D, H, W)

        Returns:
            Scalar loss tensor
        """
        def _target_for_prediction(
            pred_scale: torch.Tensor,
            target_data: Union[torch.Tensor, List[torch.Tensor]],
            index: int,
        ) -> torch.Tensor:
            if not isinstance(target_data, (list, tuple)):
                target_scale = target_data
            else:
                target_candidates = list(target_data)
                if index < len(target_candidates) and target_candidates[index].shape == pred_scale.shape:
                    target_scale = target_candidates[index]
                else:
                    target_scale = next(
                        (candidate for candidate in target_candidates if candidate.shape == pred_scale.shape),
                        target_candidates[0],
                    )

            if target_scale.shape != pred_scale.shape:
                target_scale = F.interpolate(
                    target_scale.float(),
                    size=pred_scale.shape[2:],
                    mode='nearest'
                )

            return target_scale

        if isinstance(pred, (list, tuple)):
            # Deep supervision: multiple scales
            if self.deep_supervision_weights is None:
                weights = [1.0] * len(pred)
            else:
                weights = self.deep_supervision_weights

            total_loss = torch.tensor(0.0, device=pred[0].device)
            for i, (pred_scale, weight) in enumerate(zip(pred, weights)):
                target_scale = _target_for_prediction(pred_scale, target, i)
                total_loss = total_loss + weight * self.base_loss(pred_scale, target_scale)

            return total_loss
        else:
            if isinstance(target, (list, tuple)):
                target = target[0]
            return self.base_loss(pred, target)


def build_cervitextseg_loss(
    loss_type: str = 'combined',
    dice_weight: float = 0.5,
    bce_weight: float = 0.5,
    deep_supervision: bool = False,
    pos_weight: float = None
) -> CerviTextSegLoss:
    """
    Build CerviTextSeg loss function.

    Args:
        loss_type: 'dice', 'bce', or 'combined'
        dice_weight: Weight for Dice component
        bce_weight: Weight for BCE component
        deep_supervision: Whether to use deep supervision
        pos_weight: Positive weight for class imbalance in BCE

    Returns:
        CerviTextSegLoss instance that returns scalar tensors
    """
    if loss_type == 'dice':
        base_loss = DiceLoss()
    elif loss_type == 'bce':
        base_loss = nn.BCEWithLogitsLoss(reduction='mean')
    elif loss_type == 'combined':
        base_loss = CombinedLoss(
            dice_weight=dice_weight,
            bce_weight=bce_weight,
            pos_weight=pos_weight
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Deep supervision weights following nnUNet convention:
    # higher resolution outputs get exponentially more weight
    ds_weights = None
    if deep_supervision:
        import numpy as np
        ds_weights = list(np.array([1 / (2 ** i) for i in range(5)]))
        ds_weights[-1] = 0  # ignore lowest resolution
        ds_weights = [w / sum(ds_weights) for w in ds_weights]

    return CerviTextSegLoss(
        base_loss=base_loss,
        deep_supervision_weights=ds_weights
    )
