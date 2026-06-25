"""
仅类别分类交叉熵损失
"""
import torch
import numpy as np
import matplotlib.pyplot as plt

loss = torch.load(r'C:\Users\TPG\Desktop\hipnet\results\train\dg_sim')
print(loss)
loss = np.array(loss.cpu())
x = [i for i in range(len(loss))]
plt.plot(x, loss)
plt.show()

y1 = []
y2 = []
y3 = []
y4 = []
y5 = []
y6 = []
y7 = []
y8 = []
y9 = []
y10 = []
for i in range(len(loss)):
    if i % 90 == 0:
        y1.append(loss[i])
    elif i % 90 == 1:
        y2.append(loss[i])
    elif i % 90 == 2:
        y3.append(loss[i])
    elif i % 90 == 3:
        y4.append(loss[i])
    elif i % 90 == 4:
        y5.append(loss[i])
    elif i % 90 == 5:
        y6.append(loss[i])
    elif i % 90 == 6:
        y7.append(loss[i])
    elif i % 90 == 7:
        y8.append(loss[i])
    elif i % 90 == 8:
        y9.append(loss[i])
    elif i % 90 == 9:
        y10.append(loss[i])
x_ = [i for i in range(len(y1))]
plt.plot(x_, y1, label='y2')
plt.plot(x_, y2, label='y9')
plt.plot(x_, y3, label='y6')
plt.plot(x_, y4, label='y0')  # , marker="o"
plt.plot(x_, y5, label='y3')
plt.plot(x_, y6, label='y4')
plt.plot(x_, y7, label='y5')
plt.plot(x_, y8, label='y8')
plt.plot(x_, y9, label='y7')
plt.plot(x_, y10, label='y1')
plt.legend()
plt.show()
