# -*- coding: utf-8 -*-

__author__ = "Pau Rodríguez López, ISELAB, CVC-UAB"
__email__ = "pau.rodri1@gmail.com"

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.Vgg_face_dag import vgg_face_dag

class VGG_facenet(nn.Module):
    """
    Main Class
    """

    def __init__(self,num_classes,pretrained=None):
        """
        Constructor
        """
        super(VGG_facenet,self).__init__()
        self.vgg_face = vgg_face_dag(weights_path=pretrained)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(2622,2622),
            nn.ReLU(inplace=True),
            nn.Linear(2622, num_classes)
        )

    def forward(self, x):
        x = self.vgg_face(x)
        x = self.classifier(x)
        return x


