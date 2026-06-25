from sklearn.preprocessing import OneHotEncoder
import numpy as np
from tqdm import tqdm
import torch
import cv2


def ca3_save(ca3, y, epoch):
    y = y.squeeze(0)
    y_ = onehot_(y)
    torch.save(ca3, f'C:/Users/TPG/Desktop/hipnet/results/CA3/fmap/epoch_{epoch}_type{y_}')


def dg_save(dg, y, epoch):
    y = y.squeeze(0)
    y = onehot_(y)
    # print(type(y))
    torch.save(dg, f'C:/Users/TPG/Desktop/hipnet/results/DG/fmap/epoch_{epoch}_type{y}')


def onehot(x, class_num=10):  # 将数字转换成onehot
    one_hot = []
    one_hot.append([int(j == x) for j in range(class_num)])
    # print(one_hot)
    return one_hot


def onehot_(x):  # 将onehot转换成数字
    for i in range(len(x)):
        if int(x[i]) == 1:
            return i


# 显示训练进度条的加载函数
def process_tqdm(obj, *args, **kwargs):
    try:
        return tqdm(obj, *args, **kwargs)
    except:
        return obj


def frame_handle(frame, input_dim=224):
    # 缩放到416*416
    # frame = frame.squeeze()
    # # frame = frame.transpose((2, 1, 0))
    frame = frame.transpose((1, 2, 0))
    w, h = input_dim, input_dim
    new_w = int(frame.shape[1] * min(w / frame.shape[1], h / frame.shape[0]))
    new_h = int(frame.shape[0] * min(w / frame.shape[1], h / frame.shape[0]))
    new_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_NEAREST)  # INTER_CUBIC
    # canvas = np.full((input_dim, input_dim, 1), 128)
    # canvas[(h - new_h) // 2:(h - new_h) // 2 + new_h, (w - new_w) // 2:(w - new_w) // 2 + new_w, :] = new_frame
    result = new_frame[np.newaxis, :]
    # H*W*C->C*H*W->B*C*H*W
    # canvas = canvas[:, :, ::-1].transpose((2, 0, 1)).copy()  # 先转换成RGB格式，再把C放到第一个位置，为转换成tensor做准备
    # canvas = torch.from_numpy(canvas).float().div(255.0).unsqueeze(0)  # 每个元素除以255以归一化,添加一个batch维
    return result


if __name__ == '__main__':
    onehot(1)
