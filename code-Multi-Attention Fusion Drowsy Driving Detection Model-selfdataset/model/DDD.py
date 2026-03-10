import torch
from torchvision import models
import torch.nn as nn

from .Vgg_face_dag import vgg_face_dag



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
    

if __name__ == "__main__":

    # net = dcnn(num_classess=2)

    from thop import profile
    net = MultiModel()
    input1 = torch.randn(2, 3, 224, 224) 
    flops, params = profile(net, inputs=(input1, ))
    print('FLOPs = ' + str(flops/1000**3) + 'G')
    print('Params = ' + str(params/1000**2) + 'M')