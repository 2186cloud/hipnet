import matplotlib.pyplot as plt
import torch
import numpy as np

path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\picture\pic_tensor([0]).fmap'
conv = torch.load(path)
conv = conv.cpu()
# print(conv)
fig, ax = plt.subplots()
for i in range(len(conv[0])):
    conv_i = conv[0][i]
    print(conv_i.shape[0], conv_i.shape[1])
    ax.imshow(conv_i)
    ax.axis('off')
    plt.show()

# path1 = r'C:\Users\TPG\Desktop\hipnet\data\fashionMNIST10\type1'
# conv = torch.load(path1)
# conv = conv
# # print(conv)
# fig, ax = plt.subplots()
# conv_i = conv[0]
# # print(conv_i.shape[0], conv_i.shape[1])
# ax.imshow(conv_i)
# ax.axis('off')
# plt.show()