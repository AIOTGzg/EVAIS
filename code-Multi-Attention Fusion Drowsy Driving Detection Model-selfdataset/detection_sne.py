import torch
from dataset.dataset import data_transform,MultiEpochsDataLoader,Dataset1,DDDataset
# from model.model import MyModel,resnet,LPRMyModel
from lamodel.model import MyModel
import os
from tqdm import tqdm
import time
import sys
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from grad_cam.utils import GradCAM, show_cam_on_image, center_crop_img

save_path = "save_img"

model_weight_path = 'logs/la2/epoch384_auc0.9879_f10.9573_acc0.9609.pth'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
object_ten = []
labels = []
val_path = "data/drive_detection_video/drive_image_label_test.csv"
image_path = "./data/drive_detection_video/face"
val_dataset1 = Dataset1(image_path=image_path,label_path=val_path,mode="val")
val_loader1 = MultiEpochsDataLoader(val_dataset1,
                                            batch_size=1, shuffle=False,
                                            num_workers=2,drop_last=True)
net = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=224,p1=0.6,p2=0.4,num_coders=2,num_head=8,drop=0)
# print(net)
if model_weight_path != "":
    assert os.path.exists(model_weight_path), "file {} does not exist.".format(model_weight_path)
    net.load_state_dict(torch.load(model_weight_path, map_location='cpu'))
# print(net.coders[0].encoder)
target_layers = [net.backbone.layer4[-1],net.madmodel,net.sq]
# net.to(device)
net.eval()
val_bar1 = tqdm(val_loader1, file=sys.stdout,colour='green')
for i,val_data in enumerate(val_bar1):
    val_images,val_labels,img_o = val_data
    img_o = np.array(img_o.squeeze(0))
    # print(img_o.shape)
    # start = time.time()
    # label_pre,object_ = net(val_images.to(device))
    # print(object_)
    # object_ten.append(torch.flatten(object_.detach().cpu(),start_dim=1))
    # print(val_labels.shape)
    # labels.append(int(val_labels))
    j = 0
    for layer in target_layers:
        target_layer = [layer]
        cam = GradCAM(model=net, target_layers=target_layer, use_cuda=True)
        target_category = int(val_labels)  # tabby, tabby cat
        # print(type(target_category))
        # target_category = 254  # pug, pug-dog

        grayscale_cam = cam(input_tensor=val_images, target_category=target_category)
    # print(grayscale_cam.shape)
        grayscale_cam = grayscale_cam[0, :]
        visualization = show_cam_on_image(img_o.astype(dtype=np.float32) / 255.,
                                          grayscale_cam,
                                          use_rgb=True)
        if not os.path.exists(os.path.join(save_path,str(i))):
            os.makedirs(os.path.join(save_path,str(i)))
        plt.imshow(visualization)
        plt.savefig(os.path.join(save_path,str(i),str(j)+".jpg"))
        j += 1
        # plt.show()
        # time.sleep(100)

    # end = time.time()
    # fps_show=1/(end-start)
    # val_bar1.desc = "fps{:.2f}".format(fps_show)
# object_arr = torch.concat(object_ten,dim=0)
# object_arr = np.array(object_arr)

# # print(object_arr.shape)
# object_arr2 = TSNE(n_components=2).fit_transform(object_arr)
# # colors = ['red','blue']

# data_min = np.min(object_arr2)
# data_max = np.max(object_arr2)

# normalized_data = (object_arr2 - data_min) / (data_max - data_min)
# print(normalized_data.shape)



# colors = {0: 'red', 1: 'blue'}


# for category in colors.keys():
#     plt.scatter([normalized_data[i][0] for i in range(len(normalized_data)) if labels[i] == category], 
#                 [normalized_data[i][1] for i in range(len(normalized_data)) if labels[i] == category], 
#                 color=colors[category], label='No Drowsy' if category == 0 else 'Drowsy')

# # for i,j in enumerate(labels):
# #     plt.scatter(normalized_data[i,0], normalized_data[i,1],c=colors[j],label = 'No Drowsy' if j == 0 else 'Drowsy')
# plt.legend()
# plt.show()
# np.save("object_arr.npy",object_arr)
