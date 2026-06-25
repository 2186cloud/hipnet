import numpy as np
import torch
from modules.utils import onehot_

data_index=1
path = r'C:\Users\TPG\Desktop\hipnet\results\test/output_y.npy'
data = np.load(path, allow_pickle=True)
print(data[data_index])
loss_function_ = torch.nn.CrossEntropyLoss()
CEloss = loss_function_(data[data_index][0], torch.tensor([onehot_(data[data_index][1][0])]))  # 用交叉熵作为衡量
print(CEloss)


path = r'C:\Users\TPG\Desktop\hipnet\results\test/output_y_cnn.npy'
data = np.load(path, allow_pickle=True)
print(data[data_index])
loss_function_ = torch.nn.CrossEntropyLoss()
CEloss_cnn = loss_function_(data[data_index][0], torch.tensor([onehot_(data[data_index][1][0])]))  # 用交叉熵作为衡量
print(CEloss_cnn)
