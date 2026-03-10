import os
import sys
import json
import torch.utils.data
import torch
import cv2
import numpy as np
from PIL import Image
import sys 
sys.path.append("..") 
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from tqdm import tqdm
from dataset import data_transform,Dataset,MultiEpochsDataLoader,Dataset_g,Dataset_va,Dataset1
from model import resnet50,resnet50_att,resnet50_hog,resnet50_ssh,resnet101,resnet50_natt,resnet501
from driving_face_detection.detect import face_dec

# torch.backends.cudnn.benchmark = True
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))


     # get data root path
    image_path = r'D:\vscode\dataset\drive_detection_video\face' 
    train_label_path = r'D:\vscode\dataset\drive_detection_video\drive_image_label.csv'
    val_path2 = r'D:\vscode\dataset\drive_detection\Fatigue driving img'
    val_label_path2 = r'D:\vscode\dataset\drive_detection\Fatigue driving_label_image.csv'
    val_label_path1 = r'D:\vscode\dataset\drive_detection_video\drive_image_label_test.csv'

    train_dataset = Dataset1(image_path=image_path,label_path=train_label_path,mode='train')
    val_dataset1 = Dataset1(image_path=image_path,label_path=val_label_path1,mode='val')
    val_dataset2 = Dataset_va(image_path=val_path2,label_path=val_label_path2,mode='val')
    train_num = len(train_dataset)

    # write dict into json file
    batch_size = 8
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    # train_loader = torch.utils.data.DataLoader(train_dataset,
    #                                            batch_size=batch_size, shuffle=True,
    #                                            num_workers=nw)
    train_loader = MultiEpochsDataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw)

    
    val_num = len(val_dataset1)
    val_num2 = len(val_dataset2)
    # val_loader = torch.utils.data.DataLoader(val_dataset,
    #                                         batch_size=batch_size, shuffle=False,
    #                                         num_workers=nw)
    val_loader1 = MultiEpochsDataLoader(val_dataset1,
                                            batch_size=batch_size, shuffle=False,
                                            num_workers=nw)
    val_loader2 = MultiEpochsDataLoader(val_dataset2,
                                            batch_size=1, shuffle=False,
                                            num_workers=nw)

    print("using {} images for training, {} images for validation.".format(train_num,
                                                                           val_num))
    
    net = resnet501(num_classes=2)
    freeze = False
    # load pretrain weights
    # download url: https://download.pytorch.org/models/resnet34-333f7ec4.pth
    
    #     if "fc" in key:
    #         del_key.append(key)
    model_weight_path = r"D:\vscode\model\models\pytorch_classification\Test5_resnet\resnet50-pre.pth"
    if model_weight_path != "":
        assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
        net.load_state_dict(torch.load(model_weight_path, map_location='cpu'),strict=False)
    # for param in net.parameters():
    #     param.requires_grad = False
    if freeze is True:
        for name,param in net.named_parameters():
            if "fc" not in name:
                param.requires_grad = False

    # change fc layer structure
    
    net.to(device)

    # define loss function
    loss_function = nn.CrossEntropyLoss()

    # construct an optimizer
    params = [p for p in net.parameters() if p.requires_grad]
    # optimizer = optim.Adam(params, lr=0.001)
    optimizer = optim.SGD(params, lr=0.001, momentum=0.9, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-9)

    epochs = 200
    best_acc = 0.0
    best_acc_val = 0.0
    # best_acc_eye = 0.0
    # best_acc_mouth = 0.0
    # save_path = './resNet50_best.pth'
    train_steps = len(train_loader)
    for epoch in range(epochs):
        # train
        net.train()
        running_loss = 0.
        acc_eye = 0.0
        acc_mouth = 0.0
        acc = 0.0
        num_ = 0
        train_bar = tqdm(train_loader, file=sys.stdout,colour='red')
        for step, data in enumerate(train_bar):
            images,labels = data
            optimizer.zero_grad()
            label_pre = net(images.to(device))
            loss = loss_function(label_pre, labels.to(device))
            predict = torch.max(label_pre, dim=1)[1]
            num_ += len(predict)
            acc += torch.eq(predict, labels.to(device)).sum().item()
            avg_acc = acc / num_
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            avg_loss = running_loss/(step + 1)
            train_bar.desc = "train epoch[{}/{}] loss:{:.3f} avg_loss:{:.3f}  acc:{:.4f}".format(epoch + 1,
                                                                     epochs,
                                                                     loss,
                                                                     avg_loss,
                                                                     avg_acc)
        scheduler.step()
        # validate
        net.eval()
        acc_eye = 0.0
        acc_mouth = 0.0
        acc = 0.0  # accumulate accurate number / epoch
        num_ = 0
        loss=0
        with torch.no_grad():
            val_bar1 = tqdm(val_loader1, file=sys.stdout,colour='green')
            for i,val_data in enumerate(val_bar1):
                val_images,val_labels = val_data
                label_pre = net(val_images.to(device))
                loss = loss_function(label_pre, val_labels.to(device))
                predict = torch.max(label_pre, dim=1)[1]
                num_ += len(predict)
                loss = loss / num_
                acc += torch.eq(predict, val_labels.to(device)).sum().item()
                avg_acc = acc / num_
                val_bar1.desc = "valid epoch[{}/{}]  loss:{:.4f}  acc:{:.4f}".format(epoch + 1,
                                                           epochs,loss,avg_acc)
            
            val_accurate = acc / val_num
            val__ = acc / val_num
            val_bar2 = tqdm(val_loader2, file=sys.stdout,colour='green')
            # acc1 = 0.0
            tp = 0
            fp = 0
            fn= 0
            tn = 0
            acc = 0
            for i,val_data in enumerate(val_bar2):
                val_images,label = val_data
                val_images = val_images.numpy().squeeze(0)
                resp = face_dec(val_images)
                if len(resp) == 0:
                    continue
                person_results = []
                for i in resp:
                    person = {}
                    person["bbox"] = [int(x) for x in np.round(i,0)]
                    person_results.append(person)
                right_face = person_results[0]
                for i in person_results:
                    if i["bbox"][1] > right_face["bbox"][1]:
                        right_face = i
                xm,ym,x,y = right_face["bbox"]
                imgf = val_images[ym:y,xm:x].copy()
                imgf = Image.fromarray(cv2.cvtColor(imgf,cv2.COLOR_BGR2RGB))
                imgf = data_transform["val"](imgf)
                imgf = torch.unsqueeze(imgf, dim=0)
                label_pre = net(imgf.to(device))
                predict = torch.max(label_pre, dim=1)[1]
                if  predict == 1 and label == 1:
                    tp += 1
                elif predict == 1 and label == 0:
                    fp += 1
                elif predict == 0 and label == 0:
                    tn += 1
                elif predict == 0 and label == 1:
                    fn += 1
            
            acc = (tp + tn) / (tp + tn + fn + fp)
            
            
        
        print('[epoch %d] train_loss: %.3f  val_accuracy: %.3f \n\n\n' %
              (epoch + 1, running_loss / train_steps, val_accurate))
        print(val__,acc)
        if acc > best_acc_val:
            best_acc_val = acc
            torch.save(net.state_dict(), r"D:\vscode\model\models\pytorch_classification\Test5_resnet\weights\res\1class\resnet50_bestval_acc{:.4f}.pth".format(acc))
        if val_accurate > best_acc:
            best_acc = val_accurate
            torch.save(net.state_dict(), r"D:\vscode\model\models\pytorch_classification\Test5_resnet\weights\res\1class\resnet50_best_acc{:.4f}.pth".format(val_accurate))
    state = {'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch}
    
    torch.save(net.state_dict(), r"D:\vscode\model\models\pytorch_classification\Test5_resnet\weights\res\1class\resnet50_finish")
    print('Finished Training')


if __name__ == '__main__':
    main()
