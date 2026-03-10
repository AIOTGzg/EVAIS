import numpy as np
import cv2
import torch
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
import sklearn.metrics as sklearn_metrics
from sklearn.metrics import f1_score


class myauc_f1(object):
    def __init__(self):
        self.pred_auc_all = []
        self.pred_f1_all = []
        self.labels_all = []
    def reset(self):
        self.pred_auc_all = []
        self.pred_f1_all = []
        self.labels_all = []
    def update(self,pred,labels):
        # pred: batch,n
        pred_auc = pred[:,1].detach().cpu().numpy()
        pred_f1 = torch.max(pred,dim=1)[1].detach().cpu().numpy()
        self.pred_auc_all.extend(pred_auc)
        self.pred_f1_all.extend(pred_f1)
        self.labels_all.extend(labels)
    def compute(self):
        try:
            auc_score = sklearn_metrics.roc_auc_score(self.labels_all, self.pred_auc_all) ## y_true=ground_truth
        except ValueError:
            auc_score = 0
        f1 = f1_score(self.labels_all,self.pred_f1_all)
        acc = np.equal(self.pred_f1_all,self.labels_all).sum().item() / len(self.labels_all)

        return auc_score,f1,acc


def myauc(pred,labels):
    fpr, tpr, thresholds = roc_curve(labels, pred)
    num_auc = sklearn_metrics.auc(fpr, tpr)

    return num_auc


# 精确率，召回率，F1,准确率
def p_r_f1_a(pred,labels):
    TP, FP, TN, FN = 0, 0, 0, 0
    for i in range(len(labels)):
        if labels[i] == 1 and pred[i] == 1:
            TP += 1
        if labels[i] == 0 and pred[i] == 1:
            FP += 1
        if labels[i] == 1 and pred[i] == 0:
            FN += 1
        if labels[i] == 0 and pred[i] == 0:
            TN += 1    
    
    # 精确率
    P = TP / (FP + TP)
    # 召回率
    R = TP / (TP + FN)
    # F1
    F1 = 2 / (1/P + 1/R)
    # 准确率
    ACC = (TP + TN) / (TP + FP + TN + FN)

    return P,R,F1,ACC
def get_f1(pred,labels):
    f1 = f1_score(labels,pred)
    return f1

if __name__ == '__main__':
    # label = torch.from_numpy(np.random.randint(low=0, high=2, size=[1000]))
    # predict = torch.from_numpy(np.random.uniform(0, 1, size=[1000,2]))
    # print(label.shape,predict.shape)
    # auc = myauc_f1()
    # auc.update(predict, label)
    # print(auc.compute())
    # print(sklearn_metrics.roc_auc_score(label.numpy(), predict[:,1].numpy()))
    # print(f1_score(label,torch.max(predict,dim=1)[1].numpy()))
    label1 = torch.tensor([1,1,0])
    pred1 = torch.tensor([1,1,1])
    label2 = np.array([1,1,0])
    pred2 = np.array([1,1,1])
    print(torch.eq(label1,pred1))
    print(np.equal(label2,pred2))