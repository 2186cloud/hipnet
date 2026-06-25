import matplotlib.pyplot as plt
import numpy as np

x = np.array([i + 2 for i in range(4)]).astype(dtype=np.str)
y1 = np.array([0.5207, 0.57289, 0.600927, 0.615646])  # hipnet
y2 = np.array([0.502783, 0.535387, 0.59045, 0.62832])  # ResNet18
y3 = np.array([0.39335, 0.46548, 0.52007, 0.559223])  # ResNet34
y4 = np.array([0.37468, 0.37468, 0.3794, 0.38857])  # MoblieNetV1
y5 = np.array([0.43335, 0.4626, 0.4627, 0.47257])  # ViT12
y6 = np.array([0.46793, 0.51126, 0.5369, 0.56844])  # DenseNet121
y7 = np.array([0.28378, 0.32971, 0.37963, 0.41609])  # NFNet18
y8 = np.array([0.406633, 0.470944, 0.506611, 0.516139])  # Siamese Network
y9 = np.array([0.508633, 0.533867, 0.581033, 0.629067])  # Matching Networks

plt.plot(x, y1, marker='o', color='black', markersize=5, label='HipNet', linestyle='-')
plt.plot(x, y2, marker='o', color='red', markerfacecolor='none', markeredgecolor='red', markersize=7, label='ResNet18',
         linestyle='-')
# plt.scatter(x, y3, marker='o', facecolors='none', edgecolors='blue', s=100)
plt.plot(x, y4, marker='o', color='#FFFF33', markerfacecolor='none', markeredgecolor='#FFFF33', markersize=10,
         label='MoblieNetV1', linestyle='-')
plt.plot(x, y5, marker='o', color='blue', markerfacecolor='none', markeredgecolor='blue', markersize=12, label='ViT12',
         linestyle='-')
plt.plot(x, y6, marker='o', color='#66CC00', markerfacecolor='none', markeredgecolor='#66CC00', markersize=14,
         label='DenseNet121', linestyle='-')
plt.plot(x, y7, marker='o', color='#CC3399', markerfacecolor='none', markeredgecolor='#CC3399', markersize=14,
         label='NFNet18', linestyle='--')
plt.plot(x, y8, marker='o', color='#CCCC00', markeredgecolor='none', markersize=14, label='SN',
         linestyle='--',alpha=0.5)
plt.plot(x, y9, marker='o', color='#6666FF', markeredgecolor='none', markersize=14, label='MN',
         linestyle='--',alpha=0.5)  #  markeredgecolor='#6666FF',

# 添加标题和轴标签
plt.xlabel('n-shot')
plt.ylabel('accuracy')
plt.grid()
plt.legend()
# 获取当前的坐标轴
ax = plt.gca()
# 将四个边框设置为不可见
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)

# 显示图形
plt.show()
