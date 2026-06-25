import os
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm


def get_all_fmap(path=r'C:\Users\TPG\Desktop\hipnet\results\DG\fmap'):
    file = os.listdir(path)
    for f in tqdm(file, desc='all'):
        epoch, type = f.split('_')[1], f.split('_')[2][-1]
        # while True:
        # if epoch == '0' or epoch == '1' or epoch == '2' or epoch == '3':  # 前4epoch的40个特征图
        if epoch == '10' or epoch == '30' or epoch == '35' or epoch == '38' or epoch == '79':
            fpath = os.path.join(path, f)
            dg = torch.load(fpath)
            # print(len(dg),dg)
            axis = [i for i in range(len(dg))]
            plt.figure()

            # dg = (dg - torch.min(dg)) / (torch.max(dg) - torch.min(dg))
            # result = []
            # for i in range(int(len(dg) / 32)):
            #     result.append(torch.mean(dg[(i * 32):(i * 32 + 32)]))
            # # plt.bar(axis, dg.cpu().detach().numpy())
            # axis = [i for i in range(len(result))]
            # plt.bar(axis, result)

            plt.bar(axis, dg)
            plt.title(f)
            # plt.show()
            # plt.savefig(f'D:/save_for_hipnet2_eq2/ys/{f}_.png')
            plt.savefig(f'D:/save_for_hipnet2_eq2/{f}_.png')
            plt.close()


def get_type_fmap(path=r'C:\Users\TPG\Desktop\hipnet\results\DG\fmap'):
    file = os.listdir(path)
    for f in tqdm(file, desc='type'):
        epoch, type = f.split('_')[1], f.split('_')[2][-1]
        if epoch == '0' or epoch == '1' or epoch == '2' or epoch == '3':  # 前4epoch的40个特征图
            path = os.path.join(path, type)
            fpath = os.path.join(path, f)
            if not os.path.isdir(fpath):
                os.makedirs(fpath)
            dg = torch.load(fpath)
            # print(len(dg),dg)
            axis = [i for i in range(len(dg))]
            plt.figure()
            plt.bar(axis, dg.cpu().detach().numpy())
            plt.title(f)
            # plt.show()
            plt.savefig(f'D:/save_for_hipnet/{f}.png')


get_all_fmap()
# get_type_fmap()
