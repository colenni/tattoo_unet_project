import torch

def iou_score(pred, target, threshold=0.5):
    pred = (pred > threshold).float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection

    return (intersection / (union + 1e-6)).item()
