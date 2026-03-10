import torch
import torch.nn as nn
from torchvision import models
from .Vgg_face_dag import vgg_face_dag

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
    

if __name__ == "__main__":

    # net = dcnn(num_classess=2)

    from thop import profile
    net = EnsembelNet(numclasses=2)
    input1 = torch.randn(2, 3, 224, 224) 
    flops, params = profile(net, inputs=(input1, ))
    print('FLOPs = ' + str(flops/1000**3) + 'G')
    print('Params = ' + str(params/1000**2) + 'M')