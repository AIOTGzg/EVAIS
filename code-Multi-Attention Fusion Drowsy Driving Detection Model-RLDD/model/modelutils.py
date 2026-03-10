import torch
import torch.nn as nn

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
    def __init__(self,in_channels,r,num_lanet,img_size):
        super(LRPModel,self).__init__()
        self.fc_scale = int((img_size / 16) * (img_size / 16))
        self.lanets = nn.ModuleList([LANet(in_channels,r) for i in range(num_lanet)])
        # self.lanetout = []
        self.sigmoid = nn.Sigmoid()
        self.fc         = nn.Linear(512*self.fc_scale, in_channels)
        # self.features   = nn.BatchNorm1d(in_channels, eps=1e-05)
        # nn.init.constant_(self.features.weight, 1.0)
        # self.features.weight.requires_grad = False

    def forward(self,x):
        lanetout = []
        for lanet in self.lanets:
            out = lanet(x)
            lanetout.append(out)
        out = torch.cat(lanetout,dim=1)
        out = torch.max(out,dim=1,keepdim=True)[0]
        out = self.sigmoid(out)
        out = x * out
        # out = torch.flatten(out, 1)
        # out = self.fc(out)
        # out = self.features(out)

        return out