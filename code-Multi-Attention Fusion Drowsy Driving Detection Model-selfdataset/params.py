from thop import profile
from lamodel.model import MyModel
from model.DDD import MultiModel
from model.ensemble import EnsembelNet
from model.dcnn import dcnn
from model.stream_4 import stream_4Model,stream_2Model
import torch

input = torch.randn(2, 3, 224, 224)
    
   
# model = iresnet50(pretrained=False)
# model = Model(num_classes=2,pretrained=False)
# model = Model_mobile(num_classes=2,pretrained=False)
# model = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=112,p1=0.6,p2=0.4,num_coders=2,num_head=8,drop=0.5)
# model = stream_2Model(num_classes=2)
# model = dcnn(num_classess=2)
# model = MultiModel()
model = EnsembelNet(numclasses=2)
flops, params = profile(model, inputs=(input, ))
print('FLOPs = ' + str(flops/1000**3) + 'G')
print('Params = ' + str(params/1000**2) + 'M')
# net = Model_mobile(num_classes=2,pretrained=False)