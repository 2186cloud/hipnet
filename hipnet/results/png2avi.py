import os
import cv2
import numpy as np

path = r'C:\Users\TPG\Desktop\hipnet\results\DG/'  # 路径设置（ps:路径不要出现中文！）
filelist = os.listdir(path)
filelist = sorted(filelist)  # 按照文件数字进行顺序排序

fps = 24  # 视频每秒24帧
size = (512, 512)  # 需要转为视频的图片的尺寸

video = cv2.VideoWriter("VideoTest.avi", cv2.VideoWriter_fourcc(*'DIVX'), fps, size)
# 视频保存在当前目录下

for item in filelist:
    if item.endswith('.png'):
        # 找到路径中所有后缀名为.png的文件，可以更换为.jpg或其它
        item = path + item
        img = cv2.imread(item)
        video.write(img)

video.release()
cv2.destroyAllWindows()

