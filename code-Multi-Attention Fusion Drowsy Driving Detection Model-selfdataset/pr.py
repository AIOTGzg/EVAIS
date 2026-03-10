import os 
import pandas as pd
import numpy as np

num1 = 0
num2 = 0
result_path = r'E:\vscode\model\jc\pr_test\fatigue_result_res_hog.csv'
label_path = r'E:\vscode\dataset\drive_detection\Fatigue driving_label_image1.txt'

result = pd.read_csv(result_path)
# for index in range(len(result)):
# print(result.loc[0,'file'])
label_list = []
with open(label_path,"r") as f:
    for line in f.readlines():
        line = line.strip().split(':')
        label_list.append([line[0],line[1]])
# print(result_list)
# print(label_list)
# print(type(label_list[1][0]))
tp = 0
fp = 0
fn= 0
tn = 0
# df = pd.DataFrame(label_list,columns=["file","result"])
# df.to_csv(r'D:\vscode\dataset\drive_detection\Fatigue driving_label_image.csv',index=False,encoding='gb18030')




for index in range(len(result)):
    for label in label_list:
        if label[0].strip() == str(result.loc[index,'file']):
            num1 += 1
            if str(result.loc[index,'result']) == '1' and label[1].strip() == '1':
                tp += 1
            elif str(result.loc[index,'result']) == '1' and label[1].strip() == '0':
                fp += 1
            elif str(result.loc[index,'result']) == '0' and label[1].strip() == '0':
                tn += 1
            elif str(result.loc[index,'result']) == '0' and label[1].strip() == '1':
                fn += 1

print(num1)
print(tp,fp,fn,tn)

p = tp / (tp + fp)
r = tp / (tp + fn)


acc = (tp + tn) / (tp + tn + fn + fp)

print(acc,p,r)

# 6 29 13 94
# 0.704225352112676 0.17142857142857143 0.3157894736842105 0.647887323943662 0.28125 0.25

# 0.7092198581560284 0.17647058823529413 0.3157894736842105 0.6312056737588653 0.24242424242424243 0.22857142857142856

# 0.6170212765957447 0.19298245614035087 0.5789473684210527 0.6099290780141844 0.23684210526315788 0.2571428571428571

# change 驾驶员变更 0.73 0.07 0.07\0.77 0.28 0.33

# fatigue 疲劳驾驶0.43 0.38 0.64\0.78 0.67 0.93
# fatigue_res 0.66 1.0 0.17\0.87 0.90 0.78

# look 未注视前方0.59 0.48 0.19\0.59 0.48 0.35

# 驾驶员变更 0.73 0.07 0.07  tp,fp,fn,tn ：1 13 14 72
# 疲劳驾驶0.63 0.54 0.67  tp,fp,fn,tn ：82 69 41 108
# 未注视前方0.57 0.44 0.24  tp,fp,fn,tn ：28 36 91 142

# 驾驶员变更 0.77 0.28 0.33  tp,fp,fn,tn ：5 13 10 72
# 疲劳驾驶0.78 0.67 0.93    tp,fp,fn,tn ：115 57 8 120/ 0.78 0.66 0.93  tp,fp,fn,tn ：115 58 8 119
# 未注视前方0.59 0.48 0.35  tp,fp,fn,tn ：42 45 77 133


# tp,fp,fn,tn ： 108 11 15 166
# 0.9133333333333333 0.907563025210084 0.8780487804878049
# 0.93 0.875 0.967479674796748  119 17 4 160
# 0.95 0.9354838709677419 0.943089430894309
# 119 12 4 165
# 0.9466666666666667 0.9083969465648855 0.967479674796748

# 0.74 0.6415094339622641 0.8292682926829268    102 57 21 120

# 0.7566666666666667 0.676056338028169 0.7804878048780488 96 46 27 131

# 0.8233333333333334 0.7916666666666666 0.7723577235772358  95 25 28 152

# 0.8433333333333334 0.8064516129032258 0.8130081300813008  100 24 23 153

# ssh_hog 0.8866666666666667 0.8739495798319328 0.8455284552845529

# ssh 0.8666666666666667 0.8373983739837398 0.8373983739837398
