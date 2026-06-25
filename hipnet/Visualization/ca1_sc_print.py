import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\ca1_3\ca1sc_tensor([1])'
conv = torch.load(path)
conv = conv.cpu()
print(conv)
# for i in tqdm(range(len(conv[0]))):
#     fig, ax = plt.subplots()
#     conv_i = conv[0][i].reshape((18, 18))
#     # print(conv_i.shape[0], conv_i.shape[1])
#     ax.imshow(conv_i)
#     ax.axis('off')
#     # plt.show()
#     plt.savefig(f'C:/Users/TPG/Desktop/hipnet/Visualization/save/sub/sub_{i}.png', bbox_inches='tight', pad_inches=0)
