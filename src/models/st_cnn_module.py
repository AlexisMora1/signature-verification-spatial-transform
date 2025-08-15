from src.models.losses import ComposedFocusLoss
from src.utils.utils import calculate_accuracy
import lightning as L
import torch
from torch import nn
from typing import Literal

class SpatialTransformer(L.LightningModule):
    def __init__(self):
        super().__init__()

        self.localization = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(1, 20, 5, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=1),
            nn.Conv2d(20, 20, 5, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=1),
            nn.Flatten()
        )

        self.fc_loc = nn.Sequential(
            nn.Linear(20*67*100, 20),
            nn.ReLU(),
            nn.Linear(20, 6)
        )
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1,0,0,0,1,0]))

    def forward(self, x: torch.Tensor):
        params : torch.Tensor = self.localization(x)

        params = self.fc_loc(params)

        theta = params.view(-1, 2, 3)

        grid = nn.functional.affine_grid(theta, x.size(), align_corners=False)

        x_transformed = nn.functional.grid_sample(x, grid, align_corners=False)

        return x_transformed
        

class FeatureExtraction(L.LightningModule):
    def __init__(self):
        super().__init__()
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
        
    def forward(self, x1):
        return self.model(x1)


class STCNN(L.LightningModule):
    def __init__(
        self, 
        similarity: Literal['cosine', 'euclidean'] = 'euclidean',
        optimizer: Literal["rmsprop, adam"] = 'rmsprop',
        lr: float =1e-4, 
        weight_decay: float =5e-4, 
        momentum: float =0.9   
    ):
        super().__init__()
        self.save_hyperparameters("lr",  "weight_decay", "momentum")
        # Saving the hyper parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum

        # Saving the model
        self.spatial_transformer = SpatialTransformer()
        self.feature_extraction = FeatureExtraction()

        # Saving the Loss function
        self.loss_fn = ComposedFocusLoss()

    def forward(self, x1, x2):
        x1_t = self.spatial_transformer(x1)
        x2_t = self.spatial_transformer(x2)

        x1 = self.feature_extraction(x1)
        x1_s = self.feature_extraction(x1_t)

        x2 = self.feature_extraction(x2)
        x2_s = self.feature_extraction(x2_t)

        print(f"x1.size(): {x1.size()}, x2.size(): {x2.size()}")
        print(f"x1_s.size(): {x1_s.size()}, x2_s.size(): {x2_s.size()}")

        x1_normalized = x1 / torch.linalg.vector_norm(x1, dim=1).clamp(min=1e-8)
        x1_s_normalized = x1_s / torch.linalg.vector_norm(x1_s, dim=1).clamp(min=1e-8)

        x2_normalized = x2 / torch.linalg.vector_norm(x2, dim=1).clamp(min=1e-8)
        x2_s_normalized = x2_s / torch.linalg.vector_norm(x2_s, dim=1).clamp(min=1e-8)

        return torch.cat([torch.pairwise_distance(x1_normalized, x2_normalized) / 2, torch.pairwise_distance(x1_s_normalized, x2_s_normalized) / 2], dim=0)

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
        return torch.optim.RMSprop(
            self.parameters(), 
            lr=self.lr,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
        )



        