import torch
import torch.nn as nn
import numpy as np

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


class MADModel(nn.Module):
    def __init__(self,in_channels,r,num_lanet,p):
        super(MADModel,self).__init__()
        self.lanets = nn.ModuleList([LANet(in_channels,r) for i in range(num_lanet)])
        # self.lanetout = []
        # self.sigmoid = nn.Sigmoid()
        self.p = p

    def madblock(self,x,level):
        if level < 0. or level >= 1: #level是概率值，必须在0~1之间
            raise ValueError('Dropout level must be in interval [0, 1[.')
        retain_prob = 1. - level

        b = np.random.choice(x.shape[1],x.shape[0])
        b_w = np.random.binomial(n=1,p=retain_prob,size=x.shape[0])

        for i,j in enumerate(b):
            x[i,j,:] *= b_w[i]
        # print(random_tensor)
        # print(x)
        # x /= retain_prob

        return x

    def forward(self,x):
        lanetout = []
        for lanet in self.lanets:
            map = lanet(x)
            lanetout.append(map)
        att_map = torch.cat(lanetout,dim=1)
        if self.training is True:
            att_map = self.madblock(att_map,self.p)
        att_map = torch.max(att_map,dim=1,keepdim=True)[0]
        out = x * att_map

        return out
    


        
    
