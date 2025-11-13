import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import numpy as np
import math


# https://github.com/jackfrued/Python-1/blob/master/analysis/compression_analysis/psnr.py
def psnr(original, contrast):
    """
    计算两张图像的峰值信噪比（PSNR），用于评估图像相似度（值越高，差异越小，质量越好）。
    适用于RGB三通道图像（默认像素值范围[0,1]），常用于图像重建、压缩或反演效果的量化评估。
    :param original: 原始图像（numpy数组，shape通常为(H, W, 3)）
    :param contrast: 对比图像（如重建/反演图像，numpy数组，与original形状相同）
    :return: PSNR值（单位dB，范围通常为20-50dB，100表示完全一致）
    """
    # 计算均方误差（MSE）：三通道图像需除以3取平均（单通道图像可删除/3）
    mse = np.mean((original - contrast) **2) / 3
    # 若MSE为0，说明两张图像完全一致，返回满分100dB
    if mse == 0:
        return 100
    # 像素最大值：图像已归一化到[0,1]（若为0-255未归一化图像，需改为255）
    PIXEL_MAX = 1.0
    # PSNR核心公式：20×log10(像素最大值 / √MSE)，将MSE转换为对数尺度的dB值
    PSNR = 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    return PSNR


def DLG(net, origin_grad, target_inputs):
    """
    实现深度梯度泄露攻击（Deep Leakage from Gradients），通过优化伪数据的梯度使其逼近原始梯度，
    反演客户端的原始输入数据，并用PSNR评估反演效果（用于量化联邦学习中的隐私泄露风险）。
    :param net: 联邦学习中使用的模型（与客户端训练的模型结构一致）
    :param origin_grad: 客户端上传的模型梯度（列表，元素为各层参数的梯度张量）
    :param target_inputs: 客户端的原始输入数据与模型输出（元组列表，格式为(gt_data, gt_out)）
    :return: 反演图像与原始图像的平均PSNR（值越高，反演越成功，隐私泄露风险越大；None表示计算失败）
    """
    # 损失函数：用于计算伪模型输出与伪标签的损失（模拟客户端训练损失）
    criterion = torch.nn.MSELoss()
    cnt = 0  # 有效PSNR计数（排除NaN值）
    psnr_val = 0  # 累计PSNR值（用于计算平均）

    # 遍历客户端的原始输入数据（每个样本单独反演）
    for idx, (gt_data, gt_out) in enumerate(target_inputs):
        # 生成初始伪数据和伪输出（随机初始化，与原始数据形状一致，需计算梯度）
        dummy_data = torch.randn_like(gt_data, requires_grad=True)  # 伪输入数据（待优化）
        dummy_out = torch.randn_like(gt_out, requires_grad=True)    # 伪模型输出（待优化）

        # 优化器：LBFGS适合非线性优化问题（梯度反演常用，收敛效果优于SGD）
        optimizer = torch.optim.LBFGS([dummy_data, dummy_out])

        # 记录反演过程：原始数据→初始伪数据→最终反演数据（用于后续PSNR计算）
        history = [
            gt_data.data.cpu().numpy(),  # 原始数据（基准对比）
            F.sigmoid(dummy_data).data.cpu().numpy()  # 初始伪数据（sigmoid归一化到[0,1]，与原始数据范围一致）
        ]

        # 迭代优化：最小化伪梯度与原始梯度的差异（核心反演过程）
        for iters in range(100):  # 迭代100次（次数越多反演越精准，计算成本越高）
            # LBFGS需要闭包函数计算损失和梯度
            def closure():
                optimizer.zero_grad()  # 清空梯度

                # 1. 伪数据通过sigmoid归一化后输入模型，得到伪输出
                dummpy_pred = net(F.sigmoid(dummy_data))
                # 2. 计算伪输出与伪标签的损失（模拟客户端本地训练的损失函数）
                dummpy_loss = criterion(dummpy_pred, dummy_out)
                # 3. 计算伪损失对模型参数的梯度（模拟客户端上传的原始梯度）
                dummpy_grad = torch.autograd.grad(dummpy_loss, net.parameters(), create_graph=True)

                # 4. 计算伪梯度与原始梯度的差异（平方和累加，作为优化目标）
                grad_diff = 0
                for gx, gy in zip(dummpy_grad, origin_grad):
                    grad_diff += ((gx - gy)** 2).sum()  # 逐参数累加梯度差异

                grad_diff.backward()  # 反向传播，更新伪数据和伪输出的梯度
                return grad_diff  # 返回当前梯度差异（供LBFGS优化）

            optimizer.step(closure)  # 执行优化，更新dummy_data和dummy_out

        # plt.figure(figsize=(3*len(history), 4))
        # for i in range(len(history)):
        #     plt.subplot(1, len(history), i + 1)
        #     plt.imshow(history[i])
        #     plt.title("iter=%d" % (i * 10))
        #     plt.axis('off')

        # plt.savefig(f'dlg_{algo}_{cid}_{idx}' + '.pdf', bbox_inches="tight")

        # 记录最终反演结果（sigmoid归一化到[0,1]，与原始数据范围一致）
        history.append(F.sigmoid(dummy_data).data.cpu().numpy())

        # 计算原始数据与反演数据的PSNR，评估反演效果
        p = psnr(history[0], history[2])
        if not math.isnan(p):  # 排除数值异常（如梯度爆炸导致的NaN）
            psnr_val += p
            cnt += 1

    # 返回平均PSNR（无有效数据时返回None）
    if cnt > 0:
        return psnr_val / cnt
    else:
        return None