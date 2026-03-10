import torch
import torch.nn as nn
from torchvision import models

class AlexNet(nn.Module):
    def __init__(self,num_classes,isclass=False,init_weights=False):
        super(AlexNet, self).__init__()
        self.isclass = isclass
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),  # input[3, 224, 224]  output[96, 55, 55]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                  # output[96, 27, 27]
            nn.Conv2d(96, 256, kernel_size=5, padding=2),           # output[256, 27, 27]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                  # output[256, 13, 13]
            nn.Conv2d(256, 384, kernel_size=3, padding=1),          # output[384, 13, 13]
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),          # output[384, 13, 13]
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),          # output[256, 13, 13]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                  # output[256, 6, 6]
        )
        self.linear = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 128)
        )
        # self.facelinear = nn.Sequential(
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(p=0.5),
        #     nn.Linear(128, 64)
        # )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(2048, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, num_classes),
        )
        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        # x = self.linear(x)
        # if self.isclass:
            # x = self.facelinear(x)
        x = self.classifier(x)
        return x
    
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
                
class alexnet(nn.Module):
    def __init__(self,num_classes,pretrained=False):
        super(alexnet,self).__init__()
        self.rgb_alex = models.alexnet(pretrained=pretrained)
        num_ftrs = self.rgb_alex.classifier[6].in_features
        self.rgb_alex.classifier[6] = nn.Linear(num_ftrs, num_classes)
    def forward(self,x):
        out = self.rgb_alex(x)
        return out
class alexnet_video(nn.Module):
    def __init__(self,num_classes,pretrained=False):
        super(alexnet,self).__init__()
        self.rgb_alex = models.alexnet(pretrained=pretrained)
        num_ftrs = self.rgb_alex.classifier[6].in_features
        self.rgb_alex.classifier[6] = nn.Linear(num_ftrs, num_classes)
    def forward(self,x):
        b,t,c,h,w = x.shape
        frames_features = []
        for i in range(t):
            # print(x[:,i,:,:,:].shape)
            frames_features.append(self.rgb_alex(x[:,i,:,:,:]))
        # self.frames_features.cuda(0)
        out = torch.stack(frames_features,dim=1).mean(dim=1)
        # out = self.vit(frames_features)
        # out = torch.mean(frames_features)
        return out
if __name__ == "__main__":
    net = AlexNet(num_classes=2)
    input = torch.rand(2,3,224,224)
    out = net(input)