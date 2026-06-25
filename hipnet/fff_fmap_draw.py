import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import seaborn as sns


fbox_size = 36
fbox_size_edge = 6
path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\fff\fff_tensor([0])'
fea = torch.load(path)
fea = fea.cpu()
print(fea[0][-10:])
feat = fea[0][:-10] + fea[1][:-10] + fea[2][:-10] + fea[3][:-10] + fea[4][:-10]
step = len(feat / fbox_size)
for i in tqdm(range(step)):
    fig, ax = plt.subplots()
    feature = feat[i * fbox_size:(i + 1) * fbox_size]
    feature = feature.reshape((fbox_size_edge, fbox_size_edge))
    # print(feature.shape[0], feature.shape[1])
    fea_np = feature.numpy()
    sns.heatmap(fea_np)
    # ax.imshow(feature)
    # ax.axis('off')
    # plt.show()
    plt.savefig(f'C:/Users/TPG/Desktop/hipnet/Visualization/save/fff/fff_{i}.png', bbox_inches='tight', pad_inches=0)
