import numpy as np
import os
import sys
import random
import torch
import torchvision
import torchvision.transforms as transforms
from utils.dataset_utils import check, separate_data, split_data, save_file


random.seed(1)  # 固定随机种子，确保数据集划分可复现
np.random.seed(1)
num_clients = 20  # 联邦学习客户端总数
dir_path = 'MNIST/'  # 数据集存储根目录


# Allocate data to users
def generate_dataset(dir_path, num_clients, niid, balance, partition):
    """
    生成MNIST联邦数据集：下载原始数据、合并训练/测试集、按指定策略划分给客户端、保存到本地。
    :param dir_path: 数据集存储根目录（如"MNIST/"）
    :param num_clients: 客户端总数
    :param niid: 是否为非独立同分布（True=NIID，False=IID）
    :param balance: 客户端间数据是否平衡（True=各客户端样本数相近）
    :param partition: 数据划分策略（pat/dir/exdir）
    """
    # 若存储目录不存在，创建目录
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    # 配置文件及训练/测试集存储路径
    config_path = dir_path + "config.json"  # 记录划分参数的配置文件
    train_path = dir_path + "train/"  # 客户端训练集存储路径（按ID命名）
    test_path = dir_path + "test/"    # 客户端测试集存储路径（按ID命名）

    # 检查数据集是否已按当前配置生成，若已生成则直接返回（避免重复划分）
    if check(config_path, train_path, test_path, num_clients, niid, balance, partition):
        return

    # 定义MNIST数据预处理：转为张量 + 归一化（均值0.5，标准差0.5，使像素值范围为[-1,1]）
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize([0.5, ], [0.5, ])])
    # 下载MNIST训练集（若本地无，自动下载到rawdata目录）
    trainset = torchvision.datasets.MNIST(
        root=dir_path+"rawdata",  # 原始数据存储路径
        train=True,  # 标记为训练集
        download=True,  # 自动下载
        transform=transform  # 应用预处理
    )
    # 下载MNIST测试集
    testset = torchvision.datasets.MNIST(
        root=dir_path + "rawdata",
        train=False,  # 标记为测试集
        download=True,
        transform=transform
    )

    # 批量加载所有训练集数据（一次性读取，便于后续合并）
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=len(trainset.data),  # 批大小设为训练集总数，一次性加载
        shuffle=False  # 不打乱，保持原始顺序
    )
    # 批量加载所有测试集数据
    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=len(testset.data),
        shuffle=False
    )

    # 提取加载的训练集数据和标签（覆盖原trainset的data和targets）
    for _, train_data in enumerate(trainloader, 0):
        trainset.data, trainset.targets = train_data
    # 提取加载的测试集数据和标签
    for _, test_data in enumerate(testloader, 0):
        testset.data, testset.targets = test_data

    # 合并训练集和测试集（后续将按train_ratio手动拆分训练/测试集）
    dataset_image, dataset_label = [], []

    # 扩展图像数据（训练集 + 测试集）
    dataset_image.extend(trainset.data.cpu().detach().numpy())
    dataset_image.extend(testset.data.cpu().detach().numpy())
    # 扩展标签数据（训练集 + 测试集）
    dataset_label.extend(trainset.targets.cpu().detach().numpy())
    dataset_label.extend(testset.targets.cpu().detach().numpy())
    # 转为numpy数组，便于后续划分
    dataset_image = np.array(dataset_image)
    dataset_label = np.array(dataset_label)

    # 计算数据集类别数（MNIST为10类）
    num_classes = len(set(dataset_label))
    print(f'Number of classes: {num_classes}')

    # 注释掉的备用代码（按类别分组图像，当前未使用）
    # dataset = []
    # for i in range(num_classes):
    #     idx = dataset_label == i
    #     dataset.append(dataset_image[idx])

    # 按指定策略划分数据给各客户端：返回各客户端的图像、标签、标签统计
    # class_per_client=2：每个客户端分配2个类别（仅pat/exdir策略生效）
    X, y, statistic = separate_data((dataset_image, dataset_label), num_clients, num_classes,
                                    niid, balance, partition, class_per_client=2)
    # 拆分每个客户端的数据为训练集和测试集（按train_ratio=0.75）
    train_data, test_data = split_data(X, y)
    # 保存训练集、测试集及配置文件到本地
    save_file(config_path, train_path, test_path, train_data, test_data, num_clients, num_classes,
              statistic, niid, balance, partition)

if __name__ == "__main__":
    # 解析命令行参数：
    # 第1个参数：是否为NIID（"noniid"→True，其他→False）
    # 第2个参数：是否平衡（"balance"→True，其他→False）
    # 第3个参数：划分策略（如"dir"/"exdir"/"pat"，"-"→None）
    niid = True if sys.argv[1] == "noniid" else False
    balance = True if sys.argv[2] == "balance" else False
    partition = sys.argv[3] if sys.argv[3] != "-" else None

    # 调用函数生成联邦数据集
    generate_dataset(dir_path, num_clients, niid, balance, partition)