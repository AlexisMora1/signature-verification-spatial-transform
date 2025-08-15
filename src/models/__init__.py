from src.models.signet_module import SigNet
from src.models.st_cnn_module import STCNN
import lightning as L  #

def get_model(name: str, **kwargs) -> L.LightningModule:
    models = {
        "signet": SigNet,
        "st-cnn": STCNN,
    }
    if name not in models:
        raise ValueError(f"Unknown model name: {name}")
    return models[name](**kwargs)
