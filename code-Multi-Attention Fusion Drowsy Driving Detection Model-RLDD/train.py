import argparse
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
from dataset.dataset import MultiEpochsDataLoader,Dataset
# from model.model import MyModel,resnet,LPRMyModel
from lamodel.model import Videomodel
from utils.utils import myauc_f1
import torch.distributed
from torch.utils.tensorboard import SummaryWriter 
from torch.utils.data.distributed import DistributedSampler

# from driving_face_detection.detect import face_dec

# torch.backends.cudnn.benchmark = True
def main(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # print("using {} device.".format(device))
    torch.distributed.init_process_group(backend="nccl")

    local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)


     # get data root path
    video_path = "data"
    train_label_path = "data/label/train_label.csv"
    val_path = "data/label/test_label.csv"

    train_dataset = Dataset(video_path=video_path,label_path=train_label_path,size=args.frames,mode="train")
    val_dataset = Dataset(video_path=video_path,label_path=val_path,size=args.frames,mode="val")
    sampler_train = DistributedSampler(train_dataset)
    sampler_test = DistributedSampler(val_dataset)
    train_num = len(train_dataset)

    # write dict into json file
    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    train_loader = MultiEpochsDataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=False,
                                               num_workers=nw,sampler=sampler_train)

    
    val_num = len(val_dataset)
    val_loader1 = MultiEpochsDataLoader(val_dataset,
                                            batch_size=1, shuffle=False,
                                            num_workers=nw,sampler=sampler_test)

    print("using {} images for training, {} images for validation.".format(train_num,
                                                                           val_num))
    writer = SummaryWriter(args.log_dir + "/runs")
    auc_f1_score = myauc_f1()
    # net = MyModel(num_object=2,embeding_size=512,num_classes=2,img_size=256,device=device)
    net = Videomodel(num_frames=args.frames,num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=112,p1=0.6,p2=0.3,num_coders=8,num_head=8,drop=0.3)
    # net = resnet(img_size=256,num_classes=2)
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
    epochs = args.epochs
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
            images,labels = data
            optimizer.zero_grad()
            label_pre = net(images.to(device))
            loss = loss_function(label_pre, labels.to(device))
            # print(label_pre.shape)
            # print(labels.shape)
            # print()
            # print(loss)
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
                val_images,val_labels = val_data
                label_pre = net(val_images.to(device))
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
            torch.save(net.state_dict(), args.log_dir +  "/epoch{}_auc{:.4f}_f1{:.4f}_acc{:.4f}.pth".format(epoch,auc_score,f1,acc))
            
    writer.close()
    state = {'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch}
    
    torch.save(net.state_dict(), args.log_dir + "/finish")
    print('Finished Training')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0,1,2')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--num-classes', type=int, default=2)
    parser.add_argument('--log_dir',type=str,default='logs/la2')
    parser.add_argument('--frames', type=int, default=40)
    args = parser.parse_args()

    main(args)
