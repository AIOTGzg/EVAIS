import torch
import torch.nn as nn
from torchvision import models
from model.Vgg_face_dag import vgg_face_dag

class EnsembelNet(nn.Module):
    def __init__(self,numclasses,pretrained=False):
        super(EnsembelNet,self).__init__()
        self.resnet = models.resnet50(num_classes=numclasses,pretrained=pretrained)
        self.rgb_alex = models.alexnet(pretrained=pretrained)
        num_ftrs = self.rgb_alex.classifier[6].in_features
        self.rgb_alex.classifier[6] = nn.Linear(num_ftrs, numclasses)

        self.flow_alex = models.alexnet(pretrained=pretrained)
        num_ftrs = self.flow_alex.classifier[6].in_features
        self.flow_alex.classifier[6] = nn.Linear(num_ftrs, numclasses)


        self.rgb_vgg = vgg_face_dag()
        num_ftrs = self.rgb_vgg .fc8.in_features
        self.rgb_vgg.fc8 = nn.Linear(num_ftrs, numclasses)

    def ensembel(self,x1,x2,x3,x4):
        out = (x1 + x2 + x3 + x4) / 4
        return out
    
    def forward(self,x):
        alex_out = self.rgb_alex(x)
        res_out = self.resnet(x)
        vgg_out = self.rgb_vgg(x)
        flow_out = self.flow_alex(x)

        out =  self.ensembel(alex_out,res_out,vgg_out,flow_out)

        return out
    

class Ensembel_video(nn.Module):
    
    def __init__(self,numclasses,pretrained=False):
        super().__init__()
        self.ensembel = EnsembelNet(numclasses,pretrained=pretrained)
    
     
    def forward(self,x):
        b,t,c,h,w = x.shape
        frames_features = []
        for i in range(t):
            # print(x[:,i,:,:,:].shape)
            frames_features.append(self.ensembel(x[:,i,:,:,:]))
        # self.frames_features.cuda(0)
        out = torch.stack(frames_features,dim=1).mean(dim=1)
        # out = self.vit(frames_features)
        # out = torch.mean(frames_features)
        return out