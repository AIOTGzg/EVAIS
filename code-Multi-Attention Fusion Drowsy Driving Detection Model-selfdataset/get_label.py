import os
import pandas as pd
from sklearn.model_selection import train_test_split
path = r"E:\vscode\dataset\fatigue\Driver Drowsiness Dataset"

result = []
for dir in os.listdir(path):
    for file in os.listdir(os.path.join(path,dir)):
        result.append([file,dir])
train_classes,test_classes = train_test_split(result,test_size=0.2,random_state=44)
df1 = pd.DataFrame(train_classes,columns=["file","label"])
df1.to_csv(r'E:\vscode\dataset\fatigue\Driver Drowsiness Dataset\train_label.csv',index=False,encoding='gb18030')
df2 = pd.DataFrame(test_classes,columns=["file","label"])
df2.to_csv(r'E:\vscode\dataset\fatigue\Driver Drowsiness Dataset\test_label.csv',index=False,encoding='gb18030')