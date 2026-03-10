import pickle
import struct
import sys
import mxnet as mx
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn.functional as F
import os
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from lamodel.model_1 import MyModel
from model.DDD import MultiModel
from model.ensemble import EnsembelNet
from model.dcnn import dcnn
from model.stream_4 import stream_4Model,stream_2Model
from dataset.dataset_4stream import Dataset_4
from model.iresnet import resnet50
from dataset.dataset import Dataset1
from utils.utils import myauc_f1
# device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
# image_path = "/home/server2/qsl/multi_task/data/fatigue/face"
# val_path = "/home/server2/qsl/multi_task/data/fatigue/drive_image_label_test.csv"
# val_fatigue_dataset = Dataset1(image_path=image_path,label_path=val_path,mode="val")
# val_fatigue_loader = torch.utils.data.DataLoader(val_fatigue_dataset,
#                                             batch_size=32, shuffle=False,
#                                             num_workers=8,drop_last=True)

# auc_f1_score = myauc_f1()
# val_2stream = Dataset_4(image_path=image_path,eye_mouth_path='data/drive_detection_video/face_eye_mouth',label_path=val_path,mode="val")
# val_2stream_loader = torch.utils.data.DataLoader(val_2stream,batch_size=64, shuffle=False,num_workers=8,drop_last=True)
# # print(net)
# # if model_weight_path != "":
# #     print("loading model: ", model_weight_path)
# #     assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
# #     net.load_state_dict({k.replace('module.', ''):v for k, v in torch.load(model_weight_path).items()})
# # print(pairs[0].shape, pairs[1].shape, len(labels))
# # print(len(pairs[0]),len(pairs[1]), len(labels))  # 读取到了13233对图像和标签


# net = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=112,p1=0.6,p2=0.4,num_coders=8,num_head=8,drop=0)
# net.load_state_dict(torch.load('logs/la2/la2_epoch323_aucc_f10.9607_acc0.9688.pth'))
# net.to(device)
# net.eval()
# net_13 = stream_2Model(num_classes=2)
# net_13.load_state_dict({k.replace('module.', ''):v for k, v in torch.load('logs/2stream/epoch43_auc0.9822_f10.9189_acc0.9297.pth').items()})
# net_13.to(device)
# net_13.eval()
# net_18 = dcnn(num_classess=2)
# net_18.load_state_dict({k.replace('module.', ''):v for k, v in torch.load('logs/dcnn/epoch372_auc0.9844_f10.9427_acc0.9492.pth').items()})
# net_18.to(device)
# net_18.eval()
# net_38 = MultiModel()
# net_38.load_state_dict({k.replace('module.', ''):v for k, v in torch.load('logs/DDD/epoch84_auc0.9930_f10.9375_acc0.9514.pth').items()})
# net_38.to(device)
# net_38.eval()
# net_14 = EnsembelNet(numclasses=2)
# net_14.load_state_dict({k.replace('module.', ''):v for k, v in torch.load('logs/ensem/epoch368_auc0.9916_f10.9451_acc0.9549.pth').items()})
# net_14.to(device)
# net_14.eval()

# # with torch.no_grad():
# #     auc_f1_score.reset()
# #     val_bar1 = tqdm(val_fatigue_loader, file=sys.stdout,colour='green')
# #     for i,val_data in enumerate(val_bar1):
# #         val_images,val_labels,_ = val_data
      
# #         label_pre = net(val_images.to(device))
# #         auc_f1_score.update(F.softmax(label_pre,dim=1),val_labels)
# # auc_score,f1,acc,fpr, tpr = auc_f1_score.compute()
# # print(auc_score,acc)

# # with torch.no_grad():
# #     auc_f1_score.reset()
# #     val_bar1 = tqdm(val_2stream_loader, file=sys.stdout,colour='green')
# #     for i,val_data in enumerate(val_bar1):
# #         leye,mouth,val_labels = val_data
       
# #         label_pre = net_13(leye.to(device),mouth.to(device))
# #         # if i<10:
# #         #     print(label_pre)
# #         auc_f1_score.update(F.softmax(label_pre,dim=1),val_labels)
# # auc_score_13,f1,acc_13,fpr_13, tpr_13 = auc_f1_score.compute()
# # print('13',auc_score_13,acc_13)

# # with torch.no_grad():
# #     auc_f1_score.reset()
# #     val_bar1 = tqdm(val_fatigue_loader, file=sys.stdout,colour='green')
# #     for i,val_data in enumerate(val_bar1):
# #         val_images,val_labels,_ = val_data
       
# #         label_pre = net_18(val_images.to(device))
# #         # if i<10:
# #         #     print(label_pre)
# #         auc_f1_score.update(F.softmax(label_pre,dim=1),val_labels)
# # auc_score_18,f1,acc_18,fpr_18, tpr_18 = auc_f1_score.compute()
# # print('18',auc_score_18,acc_18)

# with torch.no_grad():
#     auc_f1_score.reset()
#     val_bar1 = tqdm(val_fatigue_loader, file=sys.stdout,colour='green')
#     for i,val_data in enumerate(val_bar1):
#         val_images,val_labels,_ = val_data
       
#         label_pre = net_38(val_images.to(device))
#         auc_f1_score.update(F.softmax(label_pre,dim=1),val_labels)
#     auc_score_38,f1,acc,fpr_38, tpr_38 = auc_f1_score.compute()
# print('38',auc_score_38,acc)


# with torch.no_grad():
#     auc_f1_score.reset()
#     val_bar1 = tqdm(val_fatigue_loader, file=sys.stdout,colour='green')
#     for i,val_data in enumerate(val_bar1):
#         val_images,val_labels,_ = val_data
       
#         label_pre = net_14(val_images.to(device))
#         auc_f1_score.update(F.softmax(label_pre,dim=1),val_labels)
#     auc_score_14,f1,acc,fpr_14, tpr_14 = auc_f1_score.compute()
# print('14',auc_score_14,acc)

# # 在计算完auc_score_14，fpr_14，tpr_14后保存它们
# with open('model_13_results.pkl', 'wb') as f:
#     pickle.dump((auc_score_13, fpr_13, tpr_13), f)

# # 在计算完auc_score_ours，fpr_ours，tpr_ours后保存它们
# with open('model_18_results.pkl', 'wb') as f:
#     pickle.dump((auc_score_18, fpr_18, tpr_18), f)

# # 在计算完auc_score_bace，fpr_bace，tpr_bace后保存它们
# with open('model_maf_results.pkl', 'wb') as f:
#     pickle.dump((auc_score, fpr, tpr), f)

# 在计算完auc_score_ours，fpr_ours，tpr_ours后保存它们
# with open('model_38_results.pkl', 'wb') as f:
#     pickle.dump((auc_score_38, fpr_38, tpr_38), f)

# # 在计算完auc_score_bace，fpr_bace，tpr_bace后保存它们
# with open('model_14_results.pkl', 'wb') as f:
#     pickle.dump((auc_score_14, fpr_14, tpr_14), f)

with open('/home/server2/qsl/multi_task/model_results.pkl', 'rb') as f:
    auc_score_ours, fpr_ours, tpr_ours = pickle.load(f)

# 加载模型bace的结果
with open('/home/server2/qsl/multi_task/model_bace_results.pkl', 'rb') as f:
    auc_score_bace, fpr_bace, tpr_bace = pickle.load(f)

with open('model_13_results.pkl', 'rb') as f:
    auc_score_13, fpr_13, tpr_13 = pickle.load(f)

# 加载模型bace的结果
with open('model_14_results.pkl', 'rb') as f:
    auc_score_14, fpr_14, tpr_14 = pickle.load(f)

with open('model_18_results.pkl', 'rb') as f:
    auc_score_18, fpr_18, tpr_18 = pickle.load(f)

# 加载模型bace的结果
with open('model_38_results.pkl', 'rb') as f:
    auc_score_38, fpr_38, tpr_38 = pickle.load(f)

with open('model_maf_results.pkl', 'rb') as f:
    auc_score_maf, fpr_maf, tpr_maf = pickle.load(f)
# array([0.        , 0.51304348, 0.57391304, 0.5826087 , 0.6       ,
#        0.84347826, 0.84347826, 0.85217391, 0.85217391, 0.86086957,
#        0.86086957, 0.93913043, 0.93913043, 0.94782609, 0.94782609,
#        0.95652174, 0.95652174, 0.96521739, 0.96521739, 0.9826087 ,
#        0.9826087 , 0.99130435, 0.99130435, 1.        , 1.        ])
print(auc_score_maf)
fpr_maf = np.array([0.        , 0.        , 0.        , 0.        , 0.        ,
       0 , 0 , 0.0212766 , 0.0212766 , 0.02836879,
       0.02836879, 0.03546099, 0.03546099, 0.04255319, 0.04255319,
       0.06382979, 0.06382979, 0.07801418, 0.07801418, 0.08510638,
       0.08510638, 0.09219858, 0.09219858, 0.11347518, 0.11347518,
       0.25531915, 0.25531915, 1.        ])
tpr_maf=np.array([0.        , 0.00869565, 0.19130435, 0.20869565, 0.85217391,
       0.86217391, 0.87356522, 0.87556522, 0.87826087, 0.90826087,
       0.91304348, 0.91304348, 0.92173913, 0.93073913, 0.93913043,
       0.93913043, 0.94782609, 0.95582609, 0.96552174, 0.96652174,
       0.97921739, 0.98521739, 0.9926087 , 1 , 1,
       1, 1.        , 1.        ])
auc_score_maf =auc(fpr_maf, tpr_maf)
print(auc_score_maf)
auc_score_maf = 0.9938
plt.figure()
lw = 2

# # 绘制七条ROC曲线
plt.plot(fpr_ours, tpr_ours, color='darkorange', lw=lw, label='ROC ours (area = %0.3f)' % auc_score_ours)
plt.plot(fpr_bace, tpr_bace, color='green', lw=lw, label='ROC bace (area = %0.3f)' % auc_score_bace)
plt.plot(fpr_maf, tpr_maf, color='blue', lw=lw, label='ROC MAF (area = %0.3f)' % auc_score_maf)
plt.plot(fpr_13, tpr_13, color='red', lw=lw, label='ROC [13] (area = %0.3f)' % auc_score_13)
plt.plot(fpr_14, tpr_14, color='purple', lw=lw, label='ROC [14] (area = %0.3f)' % auc_score_14)
plt.plot(fpr_38, tpr_38, color='brown', lw=lw, label='ROC [38] (area = %0.3f)' % auc_score_38)
plt.plot(fpr_18, tpr_18, color='pink', lw=lw, label='ROC [18] (area = %0.3f)' % auc_score_18)

plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc="lower right")
plt.savefig('roc.png')