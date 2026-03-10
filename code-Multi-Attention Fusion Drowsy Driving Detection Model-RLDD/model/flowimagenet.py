import torch
import torch.nn as nn


class FlowimageNet(nn.Module):
    def __init__(self,num_classes):
        super(FlowimageNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=2),  # input[3, 227, 227]  output[96, 56, 56]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                  # output[96, 27, 27]
            nn.Conv2d(96, 384, kernel_size=5, padding=2),           # output[384, 27, 27]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                  # output[384, 13, 13]
            nn.Conv2d(384, 512, kernel_size=3, padding=1),          # output[512, 13, 13]
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),          # output[512, 13, 13]
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 384, kernel_size=3, padding=1),          # output[384, 13, 13]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),                  # output[384, 6, 6]
        )
    
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(384 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        # x = self.linear(x)
        # if self.isface:
        #     x = self.facelinear(x)
        x = self.classifier(x)
        return x
    