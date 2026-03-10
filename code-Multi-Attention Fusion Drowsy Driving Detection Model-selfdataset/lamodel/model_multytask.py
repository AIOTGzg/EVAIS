from .iresnet import resnet50
import torch
import torch.nn as nn

class senett(nn.Module):
    def __init__(self,input_channels):
        super(senett, self).__init__()
        self.global_pooling = nn.AdaptiveAvgPool2d(1) 
        self.fc1 = nn.Linear(input_channels, input_channels//16)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(input_channels//16, input_channels)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.global_pooling(x)
        y = y.view(b, c)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        y = y.view(b, c, 1, 1)
        return x*y

class lanet(nn.Module):
    def __init__(self, input_channels,r=2):
        super(lanet, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, input_channels//r, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(input_channels//r, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        y = self.conv1(x)
        y = self.relu(y)
        y = self.conv2(y)
        y = self.sigmoid(y)
        return x*y
    

class se_lanet(nn.Module):
    def __init__(self, input_channels):
        super(se_lanet, self).__init__()
        self.se = senett(input_channels)
        self.la = lanet(input_channels)
        self.norm = nn.BatchNorm2d(input_channels)
    
    def forward(self, x):
        y1 = self.se(x)
        y2 = self.la(x)
        y = self.norm(y1+y2+x)
        return y

class Model(nn.Module):
    # fc_scale = int( )* int(7)
    def __init__(self, num_classes,numfeatures=512,img_size=112,pretrained=False):
        super(Model, self).__init__()
        # self.model = models.resnet50(pretrained=pretrained)
        self.model = resnet50(img_size=112,pretrained=pretrained)
        self.model.fc = nn.Identity()
        self.model.dropout = nn.Identity()
        self.model.features = nn.Identity()
        # self.fc_scale = int(img_size//32)* int(img_size//32)
        # self.fc_scale = 7 * 7
        # self.model.avgpool = nn.Identity()
        # self.model.fc = nn.Identity()
        self.se_lanet1 = se_lanet(input_channels=512)
        # self.fc2 = nn.Linear(2048*self.fc_scale, numfeatures)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512,num_classes)
        # self.features = nn.BatchNorm1d(numfeatures)


    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.prelu(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.bn2(x)
        
        y1 = self.se_lanet1(x)
        out1 = self.avgpool(y1)
        out1 = torch.flatten(out1, 1)
        fatigue_out = self.fc1(out1)

        # out2 = self.fc2(y2)
        # face_out = self.features(out2)

        return fatigue_out
