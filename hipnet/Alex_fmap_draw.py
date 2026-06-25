import matplotlib.pyplot as plt
import torch

path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\AlexNet\conv_tensor([0])'
conv = torch.load(path)
conv = conv.cpu()
# print(conv)
for i in range(len(conv[0])):
    fig, ax = plt.subplots()
    conv_i = conv[0][i]
    print(conv_i.shape[0], conv_i.shape[1])
    ax.imshow(conv_i)
    ax.axis('off')
    # plt.show()
    plt.savefig(f'C:/Users/TPG/Desktop/hipnet/Visualization/save/AlexNet/conv{i}.png', bbox_inches='tight', pad_inches=0)
