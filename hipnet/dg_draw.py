import matplotlib.pyplot as plt
import torch

path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\dg\dg_tensor([0])'
conv = torch.load(path)
conv = conv.cpu()
# print(conv)
for i in range(1):
    # fig, ax = plt.subplots()
    conv_i = conv
    label = [i for i in range(1800)]
    value = [conv_i[i] for i in range(1800)]
    plt.bar(label, value, width=1)
    # ax.axis('off')
    plt.show()
    # plt.savefig(f'C:/Users/TPG/Desktop/hipnet/Visualization/save/dg/dg{i}.png', bbox_inches='tight', pad_inches=0)
