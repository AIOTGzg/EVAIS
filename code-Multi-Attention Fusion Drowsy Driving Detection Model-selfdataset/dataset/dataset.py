import torch
import torch.nn as nn
from torchvision import transforms, datasets
import torch.utils.data as data
import pandas as pd
import cv2
import os
from PIL import Image
import numpy as np

def hisEqulColor(img):  
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCR_CB)  
    channels = cv2.split(ycrcb)  
    cv2.equalizeHist(channels[0], channels[0]) #equalizeHist(in,out)  
    cv2.merge(channels, ycrcb)  
    img_eq=cv2.cvtColor(ycrcb, cv2.COLOR_YCR_CB2BGR)  
    return img_eq  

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
                                #    transforms.CenterCrop(112),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}
                                #    transforms.Normalize([0.5], [0.5])])}

class Dataset(data.Dataset):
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
        eye_label = self.df.loc[index,"eye_close"]
        mouth_label = self.df.loc[index,"yawning"]
        img = Image.open(os.path.join(self.image_path,file_name)).convert('RGB')
        # print(img.size)
        if self.mode == 'train':
            img = data_transform["train"](img)
        elif self.mode == 'val':
            img = data_transform["val"](img)
        
        eye_label = torch.tensor(eye_label)
        mouth_label = torch.tensor(mouth_label)

        return img,eye_label,mouth_label
class Dataset_va(data.Dataset):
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
        label = self.df.loc[index,"result"]
        img = cv2.imread(os.path.join(self.image_path,file_name))
        # img = Image.open(os.path.join(self.image_path,file_name)).convert('RGB')
        # print(img.size)

        # img = data_transform["val"](img)
        
        # label = torch.tensor(label)
        

        return img,label
class Dataset1(data.Dataset):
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
        eye_label = self.df.loc[index,"eye_close"]
        mouth_label = self.df.loc[index,"yawning"]
        img_f = Image.open(os.path.join(self.image_path,file_name)).convert('RGB')
        # img_f = img_f.resize((224,224))
        # img_o = np.array(img_f, dtype=np.uint8)
        # print(img.size)
        if self.mode == 'train':
            img = data_transform["train"](img_f)
        elif self.mode == 'val':
            img = data_transform["val"](img_f)
        if eye_label == 1 or mouth_label == 1:
            label = 1
        else:
            label = 0
        label = torch.tensor(label)
        # eye_label = torch.tensor(eye_label)
        # mouth_label = torch.tensor(mouth_label)

        return img,label,1

class Dataset_g(data.Dataset):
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
        eye_label = self.df.loc[index,"eye_close"]
        mouth_label = self.df.loc[index,"mouth_open"]
        img = Image.open(os.path.join(self.image_path,file_name)).convert('RGB')
        img =  np.asarray(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        img = hisEqulColor(img)
        img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        # print(img.size)
        if self.mode == 'train':
            img = data_transform["train"](img)
        elif self.mode == 'val':
            img = data_transform["val"](img)
        
        eye_label = torch.tensor(eye_label)
        mouth_label = torch.tensor(mouth_label)

        return img,eye_label,mouth_label
    

class DDDataset(data.Dataset):
    def __init__(self,image_path,label_path,mode="train"):
        super(DDDataset,self).__init__()
        self.image_path = image_path
        self.mode = mode
        self.df = pd.read_csv(label_path,encoding="GB18030")
        print('read ' + str(len(self.df)) + ' examples')
    def __len__(self):
        return len(self.df)
    def __getitem__(self, index):
        img = self.df.loc[index,"file"]
        label = self.df.loc[index,"label"]
        img_path = os.path.join(self.image_path,label,img)
        if label == "Drowsy":
            result = 1
        else:
            result = 0
        
        image = Image.open(img_path).convert('RGB')
        # print(img.size)
        if self.mode == 'train':
            image = data_transform["train"](image)
        elif self.mode == 'val':
            image = data_transform["val"](image)
        result = torch.tensor(result)
        return image,result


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

if __name__ == '__main__':

    dataset =Dataset_va(r'D:\vscode\dataset\drive_detection\Fatigue driving img',r'D:\vscode\dataset\drive_detection\Fatigue driving_label_image.csv',mode='train')
    dataloader = data.DataLoader(dataset,batch_size=1,shuffle=False)
    for i in dataloader:
        img,eye_label = i
        print(type(img))
        # print(dataset.__getitem__(i))
        print(img.shape,eye_label)
        