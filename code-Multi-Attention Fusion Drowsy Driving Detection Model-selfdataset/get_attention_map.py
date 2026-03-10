import torch
import cv2
import numpy as np
from lamodel.model import MyModel
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
save_path = '/home/server2/qsl/fatigue_detection_att/vision'
# img_path = "/home/server2/qsl/fatigue_detection_att/data/drive_detection_video/face/huawei_video_image1582.jpg"
# img_path = '/home/server2/qsl/fatigue_detection_att/data/drive_detection_video/face/huawei_video_image1881.jpg'
img_path = 'data/drive_detection_video/face'
device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")

data_transform = transforms.Compose(
    [transforms.Resize((112,112)),
     transforms.ToTensor(),
     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def att_add(img_in,attention_map):
    img_in = cv2.cvtColor(img_in,cv2.COLOR_RGB2BGR)
    amap = cv2.cvtColor(attention_map, cv2.COLOR_RGB2BGR)
    new_map = cv2.resize(amap, (img_in.shape[1], img_in.shape[0]))
    normed_mask = (new_map - np.min(new_map) )/ (np.max(new_map) - np.min(new_map))
    normed_mask = np.uint8(255 * normed_mask)
    normed_mask = cv2.applyColorMap(normed_mask, cv2.COLORMAP_JET)
    normed_mask = cv2.addWeighted(img_in, 0.6, normed_mask, 0.5, 0)
    return normed_mask
# load image
for file in tqdm(os.listdir(img_path)):
    img_in = Image.open(os.path.join(img_path,file))
    # plt.imshow(img_in)
    # [N, C, H, W]
    img = data_transform(img_in)
    # expand batch dimension
    img = torch.unsqueeze(img, dim=0)

    model = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=112,p1=0.6,p2=0.4,num_coders=8,num_head=8,drop=0.3).to(device)

    # load model weights
    weights_path = "logs/la2/la2_epoch323_auc0.9938_f10.9607_acc0.9688.pth"
    assert os.path.exists(weights_path), "file: '{}' dose not exist.".format(weights_path)
    model.load_state_dict(torch.load(weights_path, map_location=device))

    model.eval()
    with torch.no_grad():
        # predict class
        pre,attention_map,object = model(img.to(device))
        output = torch.squeeze(pre).cpu()
        attention_map = torch.squeeze(attention_map).detach().cpu().numpy()
        # print(object.shape)
        object = torch.squeeze(object).detach().cpu().numpy()

        # predict = torch.softmax(output, dim=0)
        # predict_cla = torch.argmax(predict).numpy()

    img_in = np.array(img_in)
    att_map = att_add(img_in,attention_map)
    # object_map = att_add(img_in,object)
    # img_out = cv2.cvtColor(normed_mask, cv2.COLOR_BGR2RGB)
    cv2.imwrite(os.path.join(save_path,file),att_map)
    # cv2.imwrite(os.path.join(save_path,'objectmap.jpg'),object_map)
