"""
仅类别分类交叉熵损失
"""
import torch
import numpy as np
import matplotlib.pyplot as plt

loss = torch.load(r'C:\Users\TPG\Desktop\hipnet\results\train\ca3_loss')
print(loss)
loss = np.array(loss)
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
    if i % 10 == 0:
        y1.append(loss[i])
    elif i % 10 == 1:
        y2.append(loss[i])
    elif i % 10 == 2:
        y3.append(loss[i])
    elif i % 10 == 3:
        y4.append(loss[i])
    elif i % 10 == 4:
        y5.append(loss[i])
    elif i % 10 == 5:
        y6.append(loss[i])
    elif i % 10 == 6:
        y7.append(loss[i])
    elif i % 10 == 7:
        y8.append(loss[i])
    elif i % 10 == 8:
        y9.append(loss[i])
    elif i % 10 == 9:
        y10.append(loss[i])
x_ = [i for i in range(len(y1))]
plt.plot(x_, y1, label='class:2')
plt.plot(x_, y2, label='class:9')
plt.plot(x_, y3, label='class:6')
plt.plot(x_, y4, label='class:0')  # , marker="o"
plt.plot(x_, y5, label='class:3')
plt.plot(x_, y6, label='class:4')
plt.plot(x_, y7, label='class:5')
plt.plot(x_, y8, label='class:8')
plt.plot(x_, y9, label='class:7')
plt.plot(x_, y10, label='class:1')
plt.legend()
plt.show()
