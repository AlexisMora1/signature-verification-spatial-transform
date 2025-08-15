import os
from torch.utils import data
import torch
import csv
from PIL import Image
from lightning.data import StreamingDataset

class ImageDataset(data.Dataset):
    
    def __init__(self,training_csv=None,training_dir=None,transform=None):
        with open(training_csv, newline='') as file:
            reader = csv.reader(file)
            next(reader)
            data = list(reader)
        # used to prepare the labels and images path
        self.training_data=data
        self.training_dir = training_dir    
        self.transform = transform

    def __getitem__(self, index):
        
        # getting the image path
        image1_path=os.path.join(self.training_dir,self.training_data[index][0])
        image2_path=os.path.join(self.training_dir,self.training_data[index][1])
        
        
        # Loading the image
        img0 = Image.open(image1_path)
        img1 = Image.open(image2_path)
        img0 = img0.convert("L")
        img1 = img1.convert("L")
        
        # Apply image transformations
        if self.transform is not None:
            img0 = self.transform(img0)
            img1 = self.transform(img1)
        
        return img0, img1 , torch.tensor(float(self.training_data[index][2]), dtype=torch.float32)
    
    def __len__(self):
        return len(self.training_data)
    

class ImageStreamingDataset(StreamingDataset):

    def __init__(self, transform = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transform = transform

    def __getitem__(self, index):
        item = super().__getitem__(index)
        img1, img2, label = item["image1"], item["image2"], item["class"]

        return img1, img2, label