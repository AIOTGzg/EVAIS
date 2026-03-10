import torch
from torchvision import models
import torch.nn as nn

from model.Vgg_face_dag import vgg_face_dag



class MultiModel(nn.Module):
    def __init__(self):
        """
        PANnet
        :param model_config: 单帧图片（with more info） 加上3D的多帧信息
        """
        super().__init__()


        self.rgb_alex = models.alexnet(pretrained=False)
        num_ftrs = self.rgb_alex.classifier[6].in_features
        self.rgb_alex.classifier[6] = nn.Linear(num_ftrs, 2)

        self.flow_alex = models.alexnet(pretrained=False)
        num_ftrs = self.flow_alex.classifier[6].in_features
        self.flow_alex.classifier[6] = nn.Linear(num_ftrs, 2)


        self.rgb_vgg = vgg_face_dag()
        num_ftrs = self.rgb_vgg .fc8.in_features
        self.rgb_vgg.fc8 = nn.Linear(num_ftrs, 2)


    def forward(self, rgb_img):
        ans = self.rgb_alex(rgb_img) + self.flow_alex(rgb_img) + self.rgb_alex(rgb_img)
        ans = ans/3
        return ans
    
class MultiModel_video(nn.Module):
    def __init__(self):
        super().__init__()
        self.multimodel = MultiModel()
    
    def forward(self,x):
        b,t,c,h,w = x.shape
        frames_features = []
        for i in range(t):
            # print(x[:,i,:,:,:].shape)
            frames_features.append(self.multimodel(x[:,i,:,:,:]))
        # self.frames_features.cuda(0)
        out = torch.stack(frames_features,dim=1).mean(dim=1)
        # out = self.vit(frames_features)
        # out = torch.mean(frames_features)
        return out