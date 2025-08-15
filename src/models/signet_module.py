from src.models.losses import ContrastiveDistance, FocusLoss
from src.utils.utils import calculate_accuracy
import lightning as L
import torch
from torch import nn
from typing import Literal


class SigNet(L.LightningModule):
    def __init__(
        self, 
        loss_fn: Literal['contrastive_distance', 'focus_loss'] = "contrastive_distance",
        similarity: Literal['cosine', 'euclidean'] = 'euclidean',
        optimizer: Literal["rmsprop, adam"] = 'rmsprop',
        lr: float = 1e-4, 
        weight_decay: float = 5e-4, 
        momentum: float = 0.9   
    ):
        super().__init__()
        self.save_hyperparameters("lr",  "weight_decay", "momentum")
        # Saving the hyper parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum

        # Saving the model
        self.model = nn.Sequential(
            nn.Conv2d(1, 96, 11, stride=1),
            nn.ReLU(),
            nn.LocalResponseNorm(5, alpha=0.0001, beta=0.75, k=2),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(96, 256, 5, stride=1, padding=2),
            nn.ReLU(),
            nn.LocalResponseNorm(5, alpha=0.0001, beta=0.75, k=2),
            nn.MaxPool2d(3, stride=2),
            nn.Dropout2d(0.3),
            nn.Conv2d(256, 384, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2),
            nn.Dropout2d(0.3),
            nn.Flatten(),
            nn.Linear(256*17*25, 1024),
            nn.ReLU(),
            nn.Dropout1d(0.5),
            nn.Linear(1024, 128),
            nn.ReLU(),
        )
        if not loss_fn:
            raise ValueError("Loss function must be provided.")
        self.similarity = similarity
        self.loss_fn = ContrastiveDistance() if loss_fn == 'contrastive_distance' else FocusLoss(alpha=0.25, gamma=2)
        self.optimizer = optimizer

    def forward(self, x1, x2):
        x1 = self.model(x1)
        x2 = self.model(x2)

        if self.similarity == 'cosine':
            cosine = (-1)*torch.cosine_similarity(x1, x2, 1)
            normalized_similarity = torch.clamp((1 + cosine)/2, min=1e-6, max=1 - 1e-6)
        elif self.similarity == 'euclidean':
            x1 = x1 / torch.linalg.vector_norm(x1, dim=1).clamp(min=1e-8)
            x2 = x2 / torch.linalg.vector_norm(x2, dim=1).clamp(min=1e-8)
            normalized_similarity = torch.pairwise_distance(x1, x2) / 2

        return normalized_similarity

    def training_step(self, batch, batch_idx):
        x1, x2, y = batch
        y_hat = self(x1, x2)
        loss = self.loss_fn(y_hat, y)
        self.log("train_loss", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x1, x2, y = batch
        y_hat = self(x1, x2)
        loss = self.loss_fn(y_hat, y)
        self.log('val_loss', loss, sync_dist=True)
        accuracy_dict = calculate_accuracy(y_hat, y)
        for name, acc in accuracy_dict.items():
            self.log(name, acc, on_step=False, on_epoch=True, prog_bar=(name == 'acc_0.5'), sync_dist=True)
        

    def configure_optimizers(self):
        optimizer =  torch.optim.RMSprop(
            self.parameters(), 
            lr=self.lr,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
        ) if self.optimizer == 'rmsprop' else torch.optim.Adam(
            self.parameters(), 
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        return optimizer



        