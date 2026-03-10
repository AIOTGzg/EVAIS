import torch
import torch.nn as nn
import torch.nn.functional as F


# from vit_model import ViT,Formers
# from iresnet import resnet50
# from attention import ScaledDotProductAttention,Encoder_Decoder
# from lanet import MADModel
from lamodel.vit_model import ViT,Formers
from lamodel.iresnet import resnet50
from lamodel.attention import ScaledDotProductAttention,Encoder_Decoder
from lamodel.lanet import MADModel

class MyModel(nn.Module):
    def __init__(self,num_object,num_lanet,embeding_size,num_classes,img_size,p1,p2,num_coders=8,num_head=8,drop=0.1):
        super(MyModel,self).__init__()
        self.linear_scale = int(img_size / 16) * int(img_size / 16)
        self.backbone = resnet50(img_size)
        self.object = nn.Parameter(torch.ones((1,num_object,embeding_size)))
        self.linear = nn.Sequential(nn.Linear(512*self.linear_scale,512),
                                    nn.GELU(),
                                    nn.Dropout(drop),
                                    nn.BatchNorm1d(512),
                                    nn.Linear(512,num_classes))
        self.linear = nn.Linear(512,num_classes,bias=False)
        self.pos_embedfeature = nn.Parameter(torch.ones(1,self.linear_scale, embeding_size))
        # self.avgpool = nn.AdaptiveAvgPool1d(1)
        # self.pos_embedobject = nn.Parameter(torch.ones(1,num_object, embeding_size))
        self.pos_drop = nn.Dropout(p=drop)
        self.norm = nn.BatchNorm1d(512)
        self.madmodel = MADModel(in_channels=512,r=2,num_lanet=num_lanet,p=p1)
        self.coders = nn.ModuleList([Encoder_Decoder(embeding_size=embeding_size,num_head=num_head,p=p2,drop=drop) for i in range(num_coders)])
        nn.init.trunc_normal_(self.object, std=0.02)
        nn.init.trunc_normal_(self.pos_embedfeature, std=0.02)
        # nn.init.trunc_normal_(self.pos_embedobject, std=0.02)

    def forward(self,input):
        # input  b,t,c,h,w
        features = self.backbone(input)
        object = self.object.expand(features.shape[0],-1,-1)
        features = self.madmodel(features)
        features = torch.flatten(features,2).permute(0,2,1)
        # print(features.shape)
        # b,c,h,w = features.shape
        # pos_embedfeature = self.pos_embedfeature.expand(features.shape[0],-1,-1)
        # pos_embedobject = self.pos_embedobject.expand(features.shape[0],-1,-1)
        # print(pos_embedfeature.shape)
        features = self.pos_drop(features + self.pos_embedfeature)
        # object = self.pos_drop(object + self.pos_embedobject)
        for coder in self.coders:
            object,features = coder([object,features])
        # print(features.shape)
        print(object)
        features = features.permute(0,2,1)
        out = self.avgpool(features)
        # print(out.shape)
        out = torch.flatten(out,1)
        # print(out.shape)
        # out = self.norm(out)
        # features = features.view(b,c,h,w)
        # features = self.avgpool(features)
        # features = torch.flatten(features,1)
        out = self.linear(out)

        return out
    
class Videomodel(nn.Module):
    def __init__(self,num_object,num_lanet,embeding_size,num_classes,img_size,p1,p2,num_coders=8,num_head=8,drop=0.1):
        super(Videomodel,self).__init__()
        self.freams = MyModel(num_object=num_object,num_lanet=num_lanet,
                              embeding_size=embeding_size,num_classes=num_classes,img_size=img_size,
                              p1=p1,p2=p2,num_coders=num_coders,num_head=num_head,drop=drop)
        
        # self.vit = Formers(num_frames=num_frames,num_classes=num_classes,dim=512,depth=6,heads=8,mlp_dim=512,pool='cls',channels=3,dim_head=64,dropout=0.,emb_dropout=0.)
    
    def forward(self,x):
        b,t,c,h,w = x.shape
        frames_features = []
        for i in range(t):
            # print(x[:,i,:,:,:].shape)
            frames_features.append(self.freams(x[:,i,:,:,:]))
        # self.frames_features.cuda(0)
        out = torch.stack(frames_features,dim=1).mean(dim=1)
        # out = self.vit(frames_features)
        # out = torch.mean(frames_features)
        return out



if __name__ == "__main__":
    # input1 = F.softmax(torch.rand(2,2),dim=1)
    # input2 = F.softmax(torch.rand(2,2),dim=1)
    # print(input1,input2)
    # out = torch.stack([input1,input2],dim=1)
    # print(out)
    # out = out.mean(dim=1)
    # print(out)
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    input = torch.rand(2,40,3,112,112).to(device)
    net = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=224,p1=0.6,p2=0.4,num_coders=2,num_head=8,drop=0.1)
    # net = nn.DataParallel(net,device_ids=[0,1,2])
    net = net.to(device)
    net.train()
    b,t,c,h,w = input.shape
    frames_features = []
    for i in range(t):
        # print(x[:,i,:,:,:].shape)
        frames_features.append(net(input[:,i,:,:,:]))
    # self.frames_features.cuda(0)
    out = torch.stack(frames_features,dim=1).mean(dim=1)
    
    # out = net(input)
    print(out.shape)
    print(out)
        