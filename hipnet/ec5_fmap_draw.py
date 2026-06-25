import matplotlib.pyplot as plt
import torch

fbox_size = 36
fbox_size_edge = 6
path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\ec5\ec5_tensor([0])'
fea = torch.load(path)
fea = fea.cpu()
fea = fea[0][:-10]
# print(fea)
step = len(fea / fbox_size)
for i in range(step):
    fig, ax = plt.subplots()
    feature = fea[i * fbox_size:(i + 1) * fbox_size]
    feature = feature.reshape((fbox_size_edge, fbox_size_edge))
    # print(feature.shape[0], feature.shape[1])
    ax.imshow(feature)
    ax.axis('off')
    # plt.show()
    plt.savefig(f'C:/Users/TPG/Desktop/hipnet/Visualization/save/ec5/ec5_{i}.png', bbox_inches='tight', pad_inches=0)
