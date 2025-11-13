import numpy as np
import os
import torch
from collections import defaultdict


def read_data(dataset, idx, is_train=True):
    """
    从指定路径读取单个客户端的原始数据文件（.npz格式），区分训练集和测试集。
    :param dataset: 数据集名称（如"MNIST"、"News"、"Shakespeare"）
    :param idx: 客户端ID（用于定位对应客户端的数据文件）
    :param is_train: 是否读取训练集（True=训练集，False=测试集）
    :return: 读取的原始数据（numpy加载后的字典格式，含'x'特征和'y'标签）
    """
    # 构建数据文件路径：../dataset/数据集名称/训练集/客户端ID.npz
    if is_train:
        data_dir = os.path.join('../dataset', dataset, 'train/')
    else:
        data_dir = os.path.join('../dataset', dataset, 'test/')

    file_path = data_dir + str(idx) + '.npz'  # 数据文件名：客户端ID.npz
    # 读取npz文件，允许加载pickle序列化对象，转为字典格式
    with open(file_path, 'rb') as f:
        data = np.load(f, allow_pickle=True)['data'].tolist()
    return data


def read_client_data(dataset, idx, is_train=True, few_shot=0):
    """
    读取并处理指定客户端的数据集，支持图像、文本、莎士比亚三种数据类型，可选小样本筛选。
    :param dataset: 数据集名称（如"MNIST"、"News"、"Shakespeare"）
    :param idx: 客户端ID（定位对应客户端数据）
    :param is_train: 是否读取训练集（True=训练集，False=测试集）
    :param few_shot: 小样本筛选数量（>0时启用，每个类别仅保留指定数量样本）
    :return: 处理后的数据集列表（元素为适配模型输入的元组，如(图像张量, 标签)）
    """
    # 第一步：读取原始数据（调用read_data函数）
    data = read_data(dataset, idx, is_train)

    # 第二步：根据数据集类型调用对应的处理函数
    if "News" in dataset:
        # 文本数据集（News）：处理为((文本张量, 文本长度张量), 标签)格式
        data_list = process_text(data)
    elif "Shakespeare" in dataset:
        # 莎士比亚文本数据集：处理为(文本张量, 标签)格式
        data_list = process_Shakespeare(data)
    else:
        # 图像数据集（如MNIST、CIFAR）：处理为(图像张量, 标签)格式
        data_list = process_image(data)

    # 第三步：小样本筛选（仅训练集启用，每个类别保留few_shot个样本）
    if is_train and few_shot > 0:
        shot_cnt_dict = defaultdict(int)  # 记录每个类别的已保留样本数
        data_list_new = []
        for data_item in data_list:
            # 提取标签（适配不同数据类型的标签存储格式）
            label = data_item[1].item()
            # 若当前类别未达到few_shot数量，保留该样本
            if shot_cnt_dict[label] < few_shot:
                data_list_new.append(data_item)
                shot_cnt_dict[label] += 1
        data_list = data_list_new  # 更新为筛选后的数据集

    return data_list


def process_image(data):
    """
    处理图像数据集（如MNIST、CIFAR），将原始numpy数组转为PyTorch张量，生成适配模型的输入格式。
    :param data: 原始数据字典（含'x'特征和'y'标签，numpy数组格式）
    :return: 处理后的数据集列表，每个元素为(X, y)元组：
             - X: 图像张量（float32类型，shape=(通道数, 高, 宽)或(高, 宽)）
             - y: 标签张量（int64类型，单个整数）
    """
    # 特征转为float32张量（图像像素值通常为0-255或0-1，适配模型计算）
    X = torch.Tensor(data['x']).type(torch.float32)
    # 标签转为int64张量（分类任务标签需为整数类型）
    y = torch.Tensor(data['y']).type(torch.int64)
    # 生成逐个样本的元组列表，便于DataLoader批量加载
    return [(x, y) for x, y in zip(X, y)]


def process_text(data):
    """
    处理文本数据集（如News），将原始文本特征（索引序列+长度）转为PyTorch张量，适配文本模型输入。
    :param data: 原始数据字典（含'x'（索引序列+长度）和'y'标签，numpy数组格式）
    :return: 处理后的数据集列表，每个元素为((X, X_lens), y)元组：
             - X: 文本索引序列张量（int64类型，shape=(序列长度,)）
             - X_lens: 文本实际长度张量（int64类型，单个整数）
             - y: 标签张量（int64类型，单个整数）
    """
    # 拆分文本特征为索引序列和长度（data['x']为(序列, 长度)的元组列表）
    X, X_lens = list(zip(*data['x']))
    # 标签转为int64张量
    y = torch.Tensor(data['y']).type(torch.int64)
    # 索引序列转为int64张量（文本模型需整数索引查找词嵌入）
    X = torch.Tensor(X).type(torch.int64)
    # 文本长度转为int64张量（用于模型处理变长序列）
    X_lens = torch.Tensor(X_lens).type(torch.int64)
    # 生成逐个样本的元组列表，适配文本模型输入格式
    return [((x, lens), y) for x, lens, y in zip(X, X_lens, y)]


def process_Shakespeare(data):
    """
    处理莎士比亚文本数据集，将原始特征和标签转为PyTorch张量，适配字符级文本模型输入。
    :param data: 原始数据字典（含'x'字符索引序列和'y'标签，numpy数组格式）
    :return: 处理后的数据集列表，每个元素为(X, y)元组：
             - X: 字符索引序列张量（int64类型，shape=(序列长度,)）
             - y: 标签张量（int64类型，单个整数）
    """
    # 字符索引序列转为int64张量（字符级模型需整数索引查找字符嵌入）
    X = torch.Tensor(data['x']).type(torch.int64)
    # 标签转为int64张量
    y = torch.Tensor(data['y']).type(torch.int64)
    # 生成逐个样本的元组列表，便于DataLoader批量加载
    return [(x, y) for x, y in zip(X, y)]