from torchvision.transforms.v2 import Transform
import torchvision.transforms.functional as F

class Invert(Transform):
    def __init__(self):
        super().__init__()
        
    def transform(self, img, params):
        inverted = F.invert(img)

        return inverted

class Standarize(Transform):
    def __init__(self, std):
        super().__init__()
        self.std = std
        
    def transform(self, img, params):
        standarized = img / self.std

        return standarized
        