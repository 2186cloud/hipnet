import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import seaborn as sns

fbox_size = 18*18
fbox_size_edge = 18
path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\ca3\ca3_tensor([0])'
fea = torch.load(path)
fea = fea.cpu()
print(fea[0][0][-10:])
feat = fea[0][0][:-10]
step = len(feat) // fbox_size
for i in tqdm(range(step)):
    fig, ax = plt.subplots()
    feature = feat[i * fbox_size:(i + 1) * fbox_size]
    feature = feature.reshape((fbox_size_edge, fbox_size_edge))
    # print(feature.shape[0], feature.shape[1])
    ax.imshow(feature)
    # fea_np = feature.numpy()  #
    # sns.heatmap(fea_np, annot=True)  #
    # ax.imshow(feature)
    ax.axis('off')
    # plt.show()
    plt.savefig(f'C:/Users/TPG/Desktop/hipnet/Visualization/save/tmp/ca3_{i}.png', bbox_inches='tight', pad_inches=0)
