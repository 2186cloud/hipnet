# utf-8
import numpy as np
import colorsys


def get_color_for_value(min_val, max_val, value,
                        hue_range=(0.0, 0.7),  # 色调范围
                        saturation=1.0,  # 饱和度
                        value_brightness=1.0):  # 亮度
    """
    将指定数值映射到颜色

    参数:
        min_val: 数值范围最小值
        max_val: 数值范围最大值
        value: 需要映射的具体数值
        hue_range: 色调范围，默认从蓝色(0.0)到红色(0.7)
        saturation: 颜色饱和度，范围[0,1]
        value_brightness: 颜色亮度，范围[0,1]

    返回:
        tuple: RGB颜色值，范围[0,1]
    """
    # 确保输入值在范围内
    value = np.clip(value, min_val, max_val)

    # 将数值归一化到[0,1]范围
    normalized = (value - min_val) / (max_val - min_val)

    # 计算色调值 (反转normalized使得较小值偏蓝色，较大值偏红色)
    hue = hue_range[1] - normalized * (hue_range[1] - hue_range[0])

    # 转换HSV到RGB
    rgb = colorsys.hsv_to_rgb(hue, saturation, value_brightness)

    return rgb


# 测试和可视化
def visualize_color_mapping(min_val, max_val, test_value,
                            hue_range=(0.0, 0.7),
                            saturation=1.0,
                            value_brightness=1.0):
    import matplotlib.pyplot as plt

    # 创建测试数据
    test_values = np.linspace(min_val, max_val, 100)

    # 创建图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

    # 绘制颜色条
    for val in test_values:
        color = get_color_for_value(min_val, max_val, val,
                                    hue_range, saturation, value_brightness)
        ax1.axvline(x=val, color=color, linewidth=2)

    # 标记指定值
    target_color = get_color_for_value(min_val, max_val, test_value,
                                       hue_range, saturation, value_brightness)
    ax1.axvline(x=test_value, color=target_color, linewidth=4, linestyle='--')
    ax1.text(test_value, 0.5, f'值: {test_value}',
             rotation=90, verticalalignment='center')

    ax1.set_title('颜色映射示意图')
    ax1.set_xlim(min_val, max_val)
    ax1.set_ylim(0, 1)

    # 显示指定值的颜色块
    ax2.add_patch(plt.Rectangle((0, 0), 1, 1, color=target_color))
    ax2.set_title(f'指定值 {test_value} 的颜色\nRGB: {target_color}')
    ax2.set_xlim(-0.2, 1.2)
    ax2.set_ylim(-0.2, 1.2)
    ax2.axis('off')

    plt.tight_layout()
    plt.show()


# 使用示例
if __name__ == "__main__":
    # 基本使用
    min_val = 581
    max_val = 721
    test_value = 667

    # 获取默认颜色
    color = get_color_for_value(min_val, max_val, test_value)
    print(f"默认颜色映射 RGB: {color}")

    # 可视化默认设置
    # visualize_color_mapping(min_val, max_val, test_value)

    # 使用不同的参数设置
    # 1. 高对比度设置
    # visualize_color_mapping(min_val, max_val, test_value,
    #                         hue_range=(0.0, 1.0),  # 使用更大的色调范围
    #                         saturation=1.0,  # 最大饱和度
    #                         value_brightness=1.0)  # 最大亮度

    # 2. 柔和的设置
    visualize_color_mapping(min_val, max_val, test_value,
                            hue_range=(0.0, 0.9),  # 较小的色调范围
                            saturation=0.1,  # 降低饱和度
                            value_brightness=0.9)  # 略微降低亮度
