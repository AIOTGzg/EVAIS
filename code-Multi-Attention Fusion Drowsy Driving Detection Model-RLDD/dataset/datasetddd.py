import torch
import torch.nn as nn
from torchvision import transforms, datasets
import torch.utils.data as data
import pandas as pd
import cv2
import os
from PIL import Image
import numpy as np


data_transform = {
        "train": transforms.Compose([transforms.Resize((224,224)),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomRotation(degrees=(90)),
                                    #  transforms.GaussianBlur(7, sigma=(0.1, 2.0)),
                                    #  transforms.ColorJitter(brightness=0.5, contrast=0.5, hue=0.5),
                                     transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
                                    #  transforms.Normalize([0.5], [0.5])]),
        "val": transforms.Compose([transforms.Resize((224,224)),
                                #    transforms.CenterCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}
                                #    transforms.Normalize([0.5], [0.5])])}


class Datasetdd(data.Dataset):
    def __init__(self,image_path,label_path,mode='train'):
        super().__init__()
        self.image_path = image_path
        self.label_path = label_path
        self.mode = mode
        self.df = pd.read_csv(label_path,encoding="GB18030")
        print('read ' + str(len(self.df)) + ' examples')
    
    def __len__(self):
        return len(self.df)
    def __getitem__(self, index):
        file_name = self.df.loc[index,"file"]
        label_name = self.df.loc[index,"label"]
        img = Image.open(os.path.join(self.image_path,label_name,file_name)).convert('RGB')
        # print(img.size)
        if self.mode == 'train':
            img = data_transform["train"](img)
        elif self.mode == 'val':
            img = data_transform["val"](img)
        if label_name == "Drowsy":
            label = 1
        else:
            label = 0
        label = torch.tensor(label)
        # eye_label = torch.tensor(eye_label)
        # mouth_label = torch.tensor(mouth_label)

        return img,label



class MultiEpochsDataLoader(torch.utils.data.DataLoader):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)
    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)

class _RepeatSampler(object):
    """ Sampler that repeats forever.
    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)

        