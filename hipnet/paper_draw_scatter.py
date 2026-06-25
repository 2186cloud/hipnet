import matplotlib.pyplot as plt
import numpy as np

x = np.array([i + 2 for i in range(4)])
y1 = np.array([0.5207, 0.57289, 0.600927, 0.615646])  # hipnet
y2 = np.array([0.502783, 0.535387, 0.59045, 0.62832])  # ResNet18
y3 = np.array([0.39335, 0.46548, 0.52007, 0.559223])  # ResNet34
y4 = np.array([0.37468, 0.37468, 0.3794, 0.38857])  # MoblieNetV1
y5 = np.array([0.43335, 0.4626, 0.4627, 0.47257])  # ViT12
y6 = np.array([0.46793, 0.51126, 0.5369, 0.56844])  # DenseNet121
y7 = np.array([0.28378, 0.32971, 0.37963, 0.41609])  # NFNet18
y8 = np.array([0.406633, 0.470944, 0.506611, 0.516139])  # Siamese Network
y9 = np.array([0.508633, 0.533867, 0.581033, 0.629067])  # Matching Networks

plt.scatter(x, y1, marker='o', color='black', s=25,label='HipNet')
plt.scatter(x, y2, marker='o', facecolors='none', edgecolors='red', s=50,label='ResNet18')
# plt.scatter(x, y3, marker='o', facecolors='none', edgecolors='blue', s=100)
plt.scatter(x, y4, marker='o', facecolors='none', edgecolors='#FFFF33', s=100,label='MoblieNetV1')
plt.scatter(x, y5, marker='o', facecolors='none', edgecolors='blue', s=150,label='ViT12')
plt.scatter(x, y6, marker='o', facecolors='none', edgecolors='#66CC00', s=200,label='DenseNet121')
plt.scatter(x, y7, marker='o', facecolors='none', edgecolors='#CC3399', s=250,label='NFNet18')
plt.scatter(x, y8, marker='o', facecolors='none', edgecolors='#CCCC00', s=300,label='SN')
plt.scatter(x, y9, marker='o', facecolors='none', edgecolors='#6666FF', s=350,label='MN')

# 添加标题和轴标签
plt.xlabel('shot num')
plt.ylabel('accuracy')
plt.grid()
plt.legend()
# 获取当前的坐标轴
ax = plt.gca()
# 将四个边框设置为不可见
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# ax.spines['bottom'].set_visible(False)
# ax.spines['left'].set_visible(False)

# 显示图形
plt.show()
