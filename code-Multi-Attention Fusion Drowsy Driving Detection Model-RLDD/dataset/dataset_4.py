from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn as nn
from torchvision import transforms, datasets
import torch.utils.data as data
import pandas as pd
import cv2
import os
import time
from PIL import Image
import numpy as np
from torch.utils.data import DataLoader
from prefetch_generator import BackgroundGenerator

class DataLoaderX(DataLoader):

    def __iter__(self):
        return BackgroundGenerator(super().__iter__())


data_transform = {
        "train": transforms.Compose([
            # transforms.ToTensor(),
                                     transforms.Resize((224,224),antialias=None),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomRotation(degrees=(90)),
                                    #  transforms.GaussianBlur(7, sigma=(0.1, 2.0)),
                                    #  transforms.ColorJitter(brightness=0.5, contrast=0.5, hue=0.5),
                                     transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
                                    #  transforms.Normalize([0.5], [0.5])]),
        "val": transforms.Compose([
            # transforms.ToTensor(),
                                   transforms.Resize((224,224),antialias=None),
                                #    transforms.CenterCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}
                                #    transforms.Normalize([0.5], [0.5])])}

class Dataset(data.Dataset):
    def __init__(self,video_path,label_path,size,mode='train'):
        super().__init__()
        self.video_path = video_path
        self.label_path = label_path
        self.mode = mode
        self.size = size
        # self.num_workers = num_worker
        self.df = pd.read_csv(label_path,encoding="GB18030")
        # print('read ' + str(len(self.df)) + ' examples')
    
    def __len__(self):
        return len(self.df)
    # def _multi_loader(self, tiles,transform):
    #     images = []
    #     executor = ThreadPoolExecutor(max_workers=self.num_workers)
    #     results = executor.map(self._load_transform,tiles)
    #     executor.shutdown()
    #     for result in results:
    #         images.append(transform(result))
    #     return images
    # def _load_transform(self, tile):
    #     img = Image.open(tile)

    #     # if transform is not None:
    #     #     img = transform(img)
            
    #     return img

    def read_imgs(self,sub_path,em_path,transform=None):
        X = []
        pic_name_required = []        
        pic_name_list = os.listdir(sub_path)
        
        pic_name_list = sorted(pic_name_list, key=lambda x: str(x))
        pic_name_list = sorted(pic_name_list, key=lambda x: len(x))
        
        
        num_frame = len(pic_name_list)
        if num_frame > self.size:
            step_need = (num_frame)/(self.size)
            for step in range(self.size):
                required = int(step_need * step)
                if int(step_need * (step+1)) >= num_frame:
                    pic_name_required.append(pic_name_list[-1])
                else:
                    pic_name_required.append(pic_name_list[required])
        else:
            pic_name_required = pic_name_list.copy()
        # start = time.time()
        # if self.num_workers > 0:
        #     X = self._multi_loader(pic_name_required,transform)
        # else:
        # print(sub_path)
        for frame_name in pic_name_required:
            face_p  = os.path.join(sub_path,frame_name)
            if not os.path.exists(face_p):
                print('frame_path:',face_p)
                print('sub_path:',sub_path)
                exit()
            face = Image.open(face_p)
            if not os.path.exists( os.path.join(em_path,frame_name[:-4]+"_0.jpg")):
                leye = Image.new('RGB', (224, 224), (255, 255, 255))
            else:
                leye_p = os.path.join(em_path,frame_name[:-4]+"_0.jpg")
                leye = Image.open(leye_p)
            if not os.path.exists( os.path.join(em_path,frame_name[:-4]+"_1.jpg")):
                reye = Image.new('RGB', (224, 224), (255, 255, 255))
            else:
                reye_p = os.path.join(em_path,frame_name[:-4]+"_1.jpg")
                reye = Image.open(reye_p)
            if not os.path.exists( os.path.join(em_path,frame_name[:-4]+"_2.jpg")):
                mouth = Image.new('RGB', (224, 224), (255, 255, 255))
            else:
                mouth_p = os.path.join(em_path,frame_name[:-4]+"_2.jpg")
                mouth = Image.open(mouth_p)

            
            # print('frame_path:',frame_path)
            # print(type(image))
            # print(image.size)
            if transform is not None:
                
                face = transform(face)
                leye = transform(leye)
                reye = transform(reye)
                mouth = transform(mouth)
            image = torch.stack([leye,mouth],dim=0)

            X.append(image)
        # ed = time.time()
        # print(end - start)
        X = torch.stack(X, dim=0)

        return X

    def __getitem__(self, index):
        file_name = self.df.loc[index,"file"]
        label = self.df.loc[index,"label"]
        # file_path = os.path.join(self.video_path,label,os.path.splitext(file_name)[0])
        file_path = os.path.join(self.video_path,label,str(file_name))
        em_path = os.path.join(self.video_path,label+"_eye_mouth",str(file_name))
        # print(file_path)
        if self.mode == 'train':
            imgs = self.read_imgs(file_path,em_path,transform=data_transform["train"])
        elif self.mode == 'val':
            imgs = self.read_imgs(file_path,em_path,transform=data_transform["val"])
        elif self.mode == None:
            imgs = self.read_imgs(file_path,em_path,transform=None)
        # imgs (t,c,h,w)
        # cap = cv2.VideoCapture(file_path)
        # videolist = []
        # while cap.isOpened():
            # ret,frame = cap.read()
            # if ret == False:
                # break
            # if self.mode == 'train':
                # img = data_transform["train"](frame)
            # elif self.mode == 'val':
                # img = data_transform["val"](frame)
            # videolist.append(img)
        # skip = len(videolist) // self.size
        # frames = [videolist[i] for i in range(0,len(videolist),skip)]
        # frames = frames[:self.size]
        # print(len(videolist))
        # print(num)
        # cap.release()
        # videoarry = torch.stack(frames,axis=0)
        # print(videoarry.shape)  # (frames, h, w, 3)

        
        if label == 'Drowsy_s':
            label = 1
        else:
            label = 0
        label = torch.tensor(label)
        # eye_label = torch.tensor(eye_label)
        # mouth_label = torch.tensor(mouth_label)

        return imgs,label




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
    import time
    # for i in range(0,32):
        # for k in range(0,13):
    video_path = "/home/server2/qsl/fatigue_detection_video/data/video_50/face"
    train_label_path = "/home/server2/qsl/fatigue_detection_video/data/video_50/train_label.csv"
    val_path = "/home/server2/qsl/fatigue_detection_video/data/video_50/test_label.csv"
    dataset =Dataset(video_path=video_path,label_path=train_label_path,size=40,mode=None)
    dataloader = MultiEpochsDataLoader(dataset,batch_size=12,num_workers=32,shuffle=False,pin_memory=True)
    # start = time.time()
    # start1 = start
    for num,j in enumerate(dataloader):
        imgs = j[0]
        img = imgs[0]
        img[0].show()
        img[1].show()
        img[2].show()
        img[3].show()
                
            # end = time.time()
            # print(end - start)
            # start = end
        # img,eye_label = i
        # print(type(img))
        # print(dataset.__getitem__(i))
        # print(img.shape,eye_label)
        