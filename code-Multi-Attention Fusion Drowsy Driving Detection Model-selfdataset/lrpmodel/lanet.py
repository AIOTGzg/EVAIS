import torch
import torch.nn as nn
from lrpmodel.attention import ScaledDotProductAttention,formers

class LANet(nn.Module):
    def __init__(self,in_channels,r=2):
        super(LANet,self).__init__()
        self.hiddenchannels = int(in_channels/r)
        self.conv1 = nn.Conv2d(in_channels,self.hiddenchannels,kernel_size=1,stride=1,padding=0,bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(self.hiddenchannels,1,kernel_size=1,stride=1,padding=0,bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.sigmoid(x)

        return x
    
class LRPModel(nn.Module):
    def __init__(self,in_channels,r,num_lanet):
        super(LRPModel,self).__init__()
        self.lanets = nn.ModuleList([LANet(in_channels,r) for i in range(num_lanet)])
        self.lanetout = []
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        for lanet in self.lanets:
            out = lanet(x)
            self.lanetout.append(out)
        out = torch.stack(self.lanetout,dim=1)
        out = torch.max(out,dim=1,keepdim=True)[0]
        out = self.sigmoid(out)
        out = x * out

        return out
    
class FFModel(nn.Module):
    def __init__(self,d_model,d_k,d_v,h):
        super(FFModel,self).__init__()
        self.attention = formers(d_model=d_model,d_k=d_k,d_v=d_v,h=h)
        self.weight_token = nn.Parameter(torch.zeros(1, 1, d_model))

        
    
