import torch
import cv2
import numpy as np
from lamodel.model import MyModel
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import os
from collections import OrderedDict
save_path = '/home/server2/qsl/fatigue_detection_video/vision'
img_path = "/home/server2/qsl/fatigue_detection_att/data/face/Drowsy/1240.jpg"
device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")

data_transform = transforms.Compose(
    [transforms.Resize((112,112)),
     transforms.ToTensor(),
     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def att_add(img_in,attention_map):
    img_in = cv2.cvtColor(img_in,cv2.COLOR_RGB2BGR)
    amap = cv2.cvtColor(attention_map, cv2.COLOR_RGB2BGR)
    new_map = cv2.resize(amap, (img_in.shape[1], img_in.shape[0]))
    normed_mask = new_map / np.max(new_map)
    normed_mask = np.uint8(255 * normed_mask)
    normed_mask = cv2.applyColorMap(normed_mask, cv2.COLORMAP_JET)
    normed_mask = cv2.addWeighted(img_in, 0.6, normed_mask, 0.9, 0)
    return normed_mask
# load image
img_in = Image.open(img_path)
# plt.imshow(img_in)
# [N, C, H, W]
img = data_transform(img_in)
# expand batch dimension
img = torch.unsqueeze(img, dim=0)

model = MyModel(num_object=2,num_lanet=2,embeding_size=512,num_classes=2,img_size=112,p1=0.6,p2=0.4,num_coders=8,num_head=8,drop=0.4).to(device)

# load model weights
weights_path = "/home/server2/qsl/fatigue_detection_video/logs/la2_img/epoch39_auc1.0000_f10.9999_acc0.9999.pth"
# assert os.path.exists(weights_path), "file: '{}' dose not exist.".format(weights_path)
# model.load_state_dict(torch.load(weights_path, map_location=device))
loaded_dict = torch.load(weights_path)

new_state_dict = OrderedDict()
for k, v in loaded_dict.items():
    name = k[7:] 
    new_state_dict[name] = v 

loaded_model =  model
loaded_model.state_dict = new_state_dict
loaded_model = loaded_model.to(device)

model.eval()
with torch.no_grad():
    # predict class
    pre,attention_map = model(img.to(device))
    output = torch.squeeze(pre).cpu()
    attention_map = torch.squeeze(attention_map).detach().cpu().numpy()
    # print(object.shape)
    # object = torch.squeeze(object).detach().cpu().numpy()
    
    # predict = torch.softmax(output, dim=0)
    # predict_cla = torch.argmax(predict).numpy()

img_in = np.array(img_in)
att_map = att_add(img_in,attention_map)
# object_map = att_add(img_in,object)
# img_out = cv2.cvtColor(normed_mask, cv2.COLOR_BGR2RGB)
cv2.imwrite(os.path.join(save_path,'attmap.jpg'),att_map)
# cv2.imwrite(os.path.join(save_path,'objectmap.jpg'),object_map)
