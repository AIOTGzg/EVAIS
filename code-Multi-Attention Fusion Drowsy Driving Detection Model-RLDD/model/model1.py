import torch
import torch.nn as nn

from model.modelutils import LRPModel
from model.iresnet import resnet50
from model.attention1 import ScaledDotProductAttention,Encoder_Decoder,FusionModel
# from iresnet import resnet50
# from attention1 import ScaledDotProductAttention,Encoder_Decoder,FusionModel
# from modelutils import LRPModel

class MyModel(nn.Module):
    def __init__(self,num_object,embeding_size,num_classes,img_size,num_coders=8,num_head=8,drop=0):
        super(MyModel,self).__init__()
        self.backbone = resnet50(img_size)
        self.object = nn.Parameter(torch.ones((1,num_object,embeding_size)))
        self.linear = nn.Linear(512,num_classes)
        # self.fusionmodel = FusionModel(embeding_size=embeding_size,num_head=num_head,drop=drop)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.coders = nn.ModuleList([Encoder_Decoder(embeding_size=embeding_size,num_head=num_head,drop=drop) for i in range(num_coders)])
        nn.init.trunc_normal_(self.object, std=0.02)

    def forward(self,input):
        # input  b,t,c,h,w
        features,_ = self.backbone(input)
        object = self.object.expand(features.shape[0],-1,-1)
        # print(features.shape)
        # b,c,h,w = features.shape
        # features = torch.flatten(features,2)
        features = features.unsqueeze(1)
        for coder in self.coders:
            object,features = coder([object,features])
        
        # out = self.fusionmodel(object,features)
        out = torch.flatten(features.squeeze(1),1)
        # features = features.view(b,c,h,w)
        # features = self.avgpool(features)
        # features = torch.flatten(features,1)
        out = self.linear(out)

        return out
    
class LPRMyModel(nn.Module):
    def __init__(self,num_object,embeding_size,num_classes,img_size,device,num_coders=8,num_head=8,drop=0):
        super(LPRMyModel,self).__init__()
        self.backbone = resnet50(img_size)
        # self.object = nn.Parameter(torch.ones((batch_size,num_object,embeding_size)))
        self.lprmodel = LRPModel(in_channels=512,r=2,num_lanet=num_object,img_size=img_size)
        self.linear = nn.Linear(512,num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.coders = nn.ModuleList([Encoder_Decoder(embeding_size=embeding_size,num_head=num_head,drop=drop) for i in range(num_coders)])
        # nn.init.trunc_normal_(self.object, std=0.02)

    def forward(self,input):
        features,map = self.backbone(input)
        object = self.lprmodel(map)
        print(object.shape)
        print(features.shape)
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
class resnet(nn.Module):
    def __init__(self,img_size,num_classes):
        super(resnet,self).__init__()
        self.backbone = resnet50(img_size)
        self.linear = nn.Linear(512,num_classes)
    
    def forward(self,input):
        features = self.backbone(input)
        out = self.linear(features)

        return out
    

if __name__ == "__main__":
    input = torch.randn(2,3,256,256)
    net = MyModel(num_object=8,embeding_size=512,num_classes=2,img_size=256)
    net.train()
    out = net(input)
    print(out.shape)
        