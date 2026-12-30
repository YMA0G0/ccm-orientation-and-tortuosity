import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), stride=(1, 1), padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), stride=(1, 1), padding=(1, 1))


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skel(img: torch.Tensor, iters: int = 10) -> torch.Tensor:
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class BCEDiceClDiceLoss(nn.Module):
    """Combined BCEWithLogits + Soft Dice + lambda * Soft-clDice loss."""

    def __init__(self, lambda_cldice: float = 0.5, skel_iters: int = 10, smooth: float = 1e-5):
        super().__init__()
        self.lambda_cldice = lambda_cldice
        self.skel_iters = skel_iters
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)

        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        loss_dice = 1.0 - dice.mean()

        if self.lambda_cldice > 0.0:
            skel_pred = soft_skel(probs, iters=self.skel_iters)
            skel_true = soft_skel(targets, iters=self.skel_iters)
            tprec = ((skel_pred * targets).sum(dim=(2, 3)) + self.smooth) / (
                skel_pred.sum(dim=(2, 3)) + self.smooth
            )
            tsens = ((skel_true * probs).sum(dim=(2, 3)) + self.smooth) / (
                skel_true.sum(dim=(2, 3)) + self.smooth
            )
            cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
            loss_cl = 1.0 - cl_dice.mean()
        else:
            loss_cl = 0.0

        return loss_bce + loss_dice + self.lambda_cldice * loss_cl
