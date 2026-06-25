"""
仅类别分类损失
"""
import torch
import numpy as np
import matplotlib.pyplot as plt

loss = torch.load(r'C:\Users\TPG\Desktop\hipnet\results\train\train_class_loss')
print(loss)
loss = np.array(loss)
x = [i for i in range(len(loss))]
plt.plot(x, loss)
plt.show()
