import os
import sys
import json
import torch.utils.data
import torch
import cv2
import numpy as np
from PIL import Image
import torch.nn.functional as F
import sys 
sys.path.append("..") 
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
# from dataset.dataset import data_transform,MultiEpochsDataLoader,Dataset1,DDDataset
from dataset.dataset_4stream import data_transform,Dataset_4,MultiEpochsDataLoader
# from model.model import MyModel,resnet,LPRMyModel
# from lamodel.model import MyModel
from model.stream_4 import stream_4Model,stream_2Model
# from model.dcnn import dcnn
from utils.utils import myauc_f1
from torch.utils.tensorboard import SummaryWriter 

# from driving_face_detection.detect import face_dec

# torch.backends.cudnn.benchmark = True
def main():
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    
     # get data root path
    image_path = "./data/drive_detection_video/face"
    em_path = "data/drive_detection_video/face_eye_mouth"
    train_label_path = "data/drive_detection_video/drive_image_label.csv"
    val_path = "data/drive_detection_video/drive_image_label_test.csv"

    train_dataset = Dataset_4(image_path=image_path,eye_mouth_path=em_path,label_path=train_label_path,mode="train")
    val_dataset1 = Dataset_4(image_path=image_path,eye_mouth_path=em_path,label_path=val_path,mode="val")

    train_num = len(train_dataset)

    # write dict into json file
    batch_size = 64
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    train_loader = MultiEpochsDataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw,drop_last=True)

    
    val_num = len(val_dataset1)
    val_loader1 = MultiEpochsDataLoader(val_dataset1,
                                            batch_size=batch_size, shuffle=False,
                                            num_workers=nw,drop_last=True)

    print("using {} images for training, {} images for validation.".format(train_num,
                                                                           val_num))
    writer = SummaryWriter("./log/2stream/runs")
    auc_f1_score = myauc_f1()
    # net = MyModel(num_object=2,embeding_size=512,num_classes=2,img_size=256,device=device)
    # net = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=112,p1=0.6,p2=0.4,num_coders=6,num_head=8,drop=0.3)
    # net = resnet(img_size=256,num_classes=2)
    net = stream_2Model(num_classes=2)
    # net = LPRMyModel(batch_size=batch_size,num_object=16,embeding_size=512,num_classes=2,img_size=256,device=device)
    freeze = False
    # load pretrain weights
    model_weight_path = r""
    if model_weight_path != "":
        assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
        net.load_state_dict(torch.load(model_weight_path, map_location='cpu'),strict=False)
    # change fc layer structure
    net.to(device)
    # define loss function
    loss_function = nn.CrossEntropyLoss()
    # construct an optimizer
    params = [p for p in net.parameters() if p.requires_grad]
    # optimizer = optim.Adam(params, lr=0.001)
    optimizer = optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-9)
    # scheduler = optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.85)
    # scheduler = optim.lr_scheduler.StepLR(optimizer,step_size=10,gamma=0.065)
    epochs = 400
    best_acc = 0.0
    best_acc_val = 0.0
    train_steps = len(train_loader)
    for epoch in range(epochs):
        # train
        net.train()
        auc_f1_score.reset()
        running_loss = 0.
        acc = 0.0
        num_ = 0
        train_bar = tqdm(train_loader, file=sys.stdout,colour='red')
        for step, data in enumerate(train_bar):
            leye,mouth,labels = data
            optimizer.zero_grad()
            label_pre = net(leye.to(device),mouth.to(device))
            loss = loss_function(label_pre, labels.to(device))
            auc_f1_score.update(F.softmax(label_pre,dim=1),labels)
            auc_score,f1,acc = auc_f1_score.compute()
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            avg_loss = running_loss/(step + 1)
            train_bar.desc = "train epoch[{}/{}] loss:{:.4f} avg_loss:{:.4f} auc:{:.4f} f1:{:.4f} acc:{:.4f}".format(epoch + 1,
                                                                     epochs,
                                                                     loss,
                                                                     avg_loss,
                                                                     auc_score,
                                                                     f1,
                                                                     acc)
        writer.add_scalar('train_loss', avg_loss, epoch)
        writer.add_scalar('train_acc', acc, epoch)
        writer.add_scalar('train_auc', auc_score, epoch)
        writer.add_scalar('train_f1', f1, epoch)
        scheduler.step()
        # validate
        net.eval()
        auc_f1_score.reset()
        acc = 0.0  # accumulate accurate number / epoch
        num_ = 0
        loss=0
        with torch.no_grad():
            val_bar1 = tqdm(val_loader1, file=sys.stdout,colour='green')
            for i,val_data in enumerate(val_bar1):
                leye,mouth,val_labels = val_data
                label_pre = net(leye.to(device),mouth.to(device))
                loss = loss_function(label_pre, val_labels.to(device))
                auc_f1_score.update(F.softmax(label_pre,dim=1),val_labels)
                auc_score,f1,acc = auc_f1_score.compute()
                val_bar1.desc = "valid epoch[{}/{}]  loss:{:.4f} auc:{:.4f} f1:{:.4f} acc:{:.4f}".format(epoch + 1,
                                                           epochs,loss,auc_score,f1,acc)
            
        auc_score,f1,acc = auc_f1_score.compute()
        writer.add_scalar('test_acc', acc, epoch)
        writer.add_scalar('test_auc', auc_score, epoch)
        writer.add_scalar('test_f1', f1, epoch)
            

        print('[epoch %d] train_loss: %.4f  auc: %.4f  f1: %.4f  val_accuracy: %.4f \n\n\n' %
              (epoch + 1, running_loss / train_steps,auc_score,f1, acc))

        if acc > best_acc:
            best_acc = acc
            torch.save(net.state_dict(), "logs/2stream/epoch{}_auc{:.4f}_f1{:.4f}_acc{:.4f}.pth".format(epoch,auc_score,f1,acc))
            
    writer.close()
    state = {'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch}
    
    torch.save(net.state_dict(), "logs/2stream/finish")
    print('Finished Training')


if __name__ == '__main__':
    main()
