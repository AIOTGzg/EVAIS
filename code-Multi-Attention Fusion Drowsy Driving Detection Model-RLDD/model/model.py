import torch
import torch.nn as nn
import sys 
sys.path.append("..") 

from model.iresnet import resnet50
from model.attention import ScaledDotProductAttention,Encoder_Decoder,FFmodel
from model.modelutils import LRPModel
# from modelutils import LRPModel
# from iresnet import resnet50
# from attention import ScaledDotProductAttention,Encoder_Decoder,FFmodel

class MyModel(nn.Module):
    def __init__(self,num_object,embeding_size,num_classes,img_size,device,num_coders=8,num_head=8,drop=0):
        super(MyModel,self).__init__()
        self.backbone = resnet50(img_size)
        self.object = nn.Parameter(torch.ones((1,num_object,embeding_size)))
        self.linear = nn.Linear(512,num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.coders = nn.ModuleList([Encoder_Decoder(embeding_size=embeding_size,num_head=num_head,drop=drop) for i in range(num_coders)])
        nn.init.trunc_normal_(self.object, std=0.02)

    def forward(self,input):
        features,_ = self.backbone(input)
        object = self.object.expand(features.shape[0],-1,-1)
        # print(features.shape)
        # b,c,h,w = features.shape
        # features = torch.flatten(features,2)
        features = features.unsqueeze(1)
        for coder in self.coders:
            object,features = coder([object,features])
        # features = features.view(b,c,h,w)
        # features = self.avgpool(features)
        # features = torch.flatten(features,1)
        out = self.linear(features.squeeze(1))

        return out
    
class LPRMyModel(nn.Module):
    def __init__(self,batch_size,num_object,embeding_size,num_classes,img_size,device,num_coders=8,num_head=8,drop=0):
        super(LPRMyModel,self).__init__()
        # self.fc_scale = int((img_size / 16) * (img_size / 16))
        self.backbone = resnet50(img_size)
        self.object = nn.Parameter(torch.ones((batch_size,num_object,embeding_size)))
        self.weight = nn.Parameter(torch.ones((batch_size,num_object,embeding_size)))
        self.lprmodel = LRPModel(in_channels=512,r=2,num_lanet=num_object,img_size=img_size)
        self.linear = nn.Linear(embeding_size*(2 + num_object),num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.ffmodel = FFmodel(embeding_size=embeding_size,num_head=num_head,drop=drop)
        self.coders = nn.ModuleList([Encoder_Decoder(embeding_size=embeding_size,num_head=num_head,drop=drop) for i in range(num_coders)])
        nn.init.trunc_normal_(self.object, std=0.02)

    def forward(self,input):
        features,map = self.backbone(input)
        b,c,h,w = map.shape
        map = torch.flatten(map,2).permute(0,2,1)
        object = self.object
        # print(object.shape)
        # print(features.shape)
        # b,c,h,w = features.shape
        # features = torch.flatten(features,2)
        # map = map.unsqueeze(1)
        for coder in self.coders:
            object,features = coder([object,map])
        # features = features.view(b,c,h,w)
        # features = self.avgpool(features)
        # features = torch.flatten(features,1)
        features = features.view(b,c,h,w)
        out = self.lprmodel(features)
        out = self.avgpool(torch.stack([out,features],dim=1))
        out = torch.flatten(out,2)
        out = self.ffmodel(torch.cat([out,self.weight],dim=1))
        out = torch.flatten(out,1)
        out = self.linear(out)

        return out
class resnet(nn.Module):
    def __init__(self,img_size,num_classes):
        super(resnet,self).__init__()
        self.backbone = resnet50(img_size)
        self.linear = nn.Linear(512,num_classes)
    2
    def forward(self,input):
        features,_ = self.backbone(input)
        out = self.linear(features)

        return out
    

if __name__ == "__main__":
    input = torch.randn(2,3,256,256)
    net = LPRMyModel(batch_size=2,num_object=8,embeding_size=512,num_classes=2,img_size=256,device=torch.device("cpu"))
    net.train()
    out = net(input)
    print(out.shape)
        