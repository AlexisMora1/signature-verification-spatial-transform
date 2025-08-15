import torch
import torch.nn as nn

class ContrastiveDistance(nn.Module):
    def __init__(self, margin: int = 1.0, alpha: float = 0.5, beta: float = 0.5):
        super(ContrastiveDistance, self).__init__()
        self.margin = margin
        self.alpha = alpha
        self.beta = beta

    def forward(self, distance: torch.Tensor, label: torch.Tensor):
        term_positive = self.alpha * (1 - label) * distance.pow(2)
        term_negative = self.beta * label * torch.clamp(self.margin - distance, min=0).pow(2)
        return torch.mean(term_positive + term_negative)
    
class FocusLoss(nn.Module):
    def __init__(self, alpha: float = 0.5, gamma: float = 0.5):
        super(FocusLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, similarity: torch.Tensor, label: torch.Tensor):

        term_pos = -(1 - self.alpha) * (similarity).pow(self.gamma) * torch.log(1-similarity) * (1- label)
        term_neg = -self.alpha * similarity.pow(1 - self.gamma) * torch.log(similarity) * label

        return torch.mean(term_pos + term_neg)
    
class ComposedFocusLoss(nn.Module):
    def __init__(self, flo: FocusLoss, fle: FocusLoss, lambda_: float = 3.0):
        super(ComposedFocusLoss, self).__init__()
        self.lambda_ = lambda_
        self.flo = flo
        self.fle = fle

    def forward(self, similarity: torch.Tensor, label: torch.Tensor):
        flo_loss = self.flo(similarity[0], label)

        fle_loss = self.fle(similarity[1], label)

        return flo_loss + self.lambda_ * fle_loss

