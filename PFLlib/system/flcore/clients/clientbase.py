import copy
import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn.preprocessing import label_binarize
from sklearn import metrics
from utils.data_utils import read_client_data


class Client(object):
    """
    联邦学习客户端基类，封装客户端本地数据加载、模型管理、性能评估、数据持久化等核心功能，
    为各类联邦学习算法提供标准化的客户端实现模板。
    """
    def __init__(self, args, id, train_samples, test_samples,** kwargs):
        """
        初始化客户端核心属性，包括模型、训练配置、数据信息、设备适配及优化器设置等。
        :param args: 全局配置参数（含模型、算法、学习率、批次大小等）
        :param id: 客户端唯一标识（整数）
        :param train_samples: 客户端本地训练样本总数
        :param test_samples: 客户端本地测试样本总数
        :param kwargs: 关键字参数，含慢客户端标记（train_slow/send_slow）等
        """
        torch.manual_seed(0)  # 固定随机种子，确保实验可复现
        self.model = copy.deepcopy(args.model)  # 深拷贝全局模型，保证本地模型独立性
        self.algorithm = args.algorithm  # 联邦学习算法（如FedAvg）
        self.dataset = args.dataset  # 数据集名称（如"MNIST"）
        self.device = args.device  # 计算设备（CPU/GPU，如"cuda:0"）
        self.id = id  # 客户端唯一ID
        self.save_folder_name = args.save_folder_name  # 本地结果保存目录

        self.num_classes = args.num_classes  # 任务类别数（如MNIST为10）
        self.train_samples = train_samples  # 本地训练样本数
        self.test_samples = test_samples  # 本地测试样本数
        self.batch_size = args.batch_size  # 本地训练批大小
        self.learning_rate = args.local_learning_rate  # 本地学习率
        self.local_epochs = args.local_epochs  # 每轮联邦学习的本地训练轮次
        self.few_shot = args.few_shot  # 小样本场景标记（0为非小样本）

        # 检查模型是否包含BatchNorm2d层（联邦学习中需特殊处理统计量）
        self.has_BatchNorm = False
        for layer in self.model.children():
            if isinstance(layer, nn.BatchNorm2d):
                self.has_BatchNorm = True
                break

        self.train_slow = kwargs['train_slow']  # 是否为慢训练客户端（硬件性能弱）
        self.send_slow = kwargs['send_slow']  # 是否为慢发送客户端（网络条件差）
        # 训练时间开销统计（轮次+总耗时）
        self.train_time_cost = {'num_rounds': 0, 'total_cost': 0.0}
        # 发送时间开销统计（轮次+总耗时）
        self.send_time_cost = {'num_rounds': 0, 'total_cost': 0.0}

        self.loss = nn.CrossEntropyLoss()  # 分类任务默认损失函数（交叉熵）
        # 初始化优化器（默认SGD）
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        # 学习率调度器（指数衰减）
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer,
            gamma=args.learning_rate_decay_gamma  # 衰减系数（如0.99）
        )
        self.learning_rate_decay = args.learning_rate_decay  # 是否启用学习率衰减

    def load_train_data(self, batch_size=None):
        """
        加载客户端本地训练数据，返回标准化的DataLoader对象（支持批量训练）。
        :param batch_size: 批大小（可选，默认使用客户端配置的self.batch_size）
        :return: DataLoader实例，包含预处理后的训练数据批次
        """
        if batch_size is None:
            batch_size = self.batch_size  # 未指定时使用默认批大小
        # 读取本地训练数据（调用data_utils工具函数，自动适配数据集类型）
        train_data = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
        # 返回DataLoader：shuffle=True打乱数据，drop_last=True丢弃不完整批次（保障BatchNorm稳定性）
        return DataLoader(train_data, batch_size, drop_last=True, shuffle=True)

    def load_test_data(self, batch_size=None):
        """
        加载客户端本地测试数据，返回标准化的DataLoader对象（支持批量评估）。
        :param batch_size: 批大小（可选，默认使用客户端配置的self.batch_size）
        :return: DataLoader实例，包含预处理后的测试数据批次
        """
        if batch_size is None:
            batch_size = self.batch_size  # 未指定时使用默认批大小
        # 读取本地测试数据（调用data_utils工具函数）
        test_data = read_client_data(self.dataset, self.id, is_train=False, few_shot=self.few_shot)
        # 返回DataLoader：shuffle=True避免样本顺序依赖，drop_last=False不遗漏测试样本
        return DataLoader(test_data, batch_size, drop_last=False, shuffle=True)

    def set_parameters(self, model, target):
        """
        将源模型（如服务器全局模型）的参数复制到目标模型（如客户端本地模型），确保参数完全独立。
        :param model: 源模型（提供参数的模型，如全局模型）
        :param target: 目标模型（接收参数的模型，如客户端本地模型）
        """
        # 按顺序遍历源模型和目标模型的参数，逐参数深拷贝
        for param, target_param in zip(model.parameters(), target.parameters()):
            target_param.data = param.data.clone()  # 复制参数值（深拷贝避免关联）

    def update_parameters(self, model, new_params):
        """
        用外部参数集合（如服务器聚合后的参数）更新目标模型的参数。
        :param model: 待更新的目标模型（如客户端本地模型）
        :param new_params: 新参数集合（与model.parameters()顺序一致）
        """
        # 遍历模型参数和新参数集合，逐参数更新
        for param, new_param in zip(model.parameters(), new_params):
            param.data = new_param.data.clone()  # 深拷贝新参数值

    def test_metrics(self):
        """
        评估客户端本地模型在测试集上的性能，返回正确样本数、总样本数和AUC值。
        :return: test_acc（正确样本数）、test_num（总测试样本数）、auc（平均AUC值）
        """
        testloaderfull = self.load_test_data()  # 加载完整测试集
        self.model.eval()  # 模型切换为评估模式（关闭Dropout、固定BatchNorm统计量）
        self.model.to(self.device)  # 模型移至计算设备

        test_acc = 0  # 累计正确预测样本数
        test_num = 0  # 累计测试样本总数
        y_prob = []  # 存储所有样本的预测概率（用于计算AUC）
        y_true = []  # 存储所有样本的真实标签（二值化后，用于计算AUC）

        with torch.no_grad():  # 关闭梯度计算，节省内存并加速评估
            for x, y in testloaderfull:
                # 数据移至设备（适配文本数据（列表/元组）和图像数据（单一张量））
                if isinstance(x, (list, tuple)):
                    x = [part.to(self.device) for part in x]
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                output = self.model(x)  # 前向传播，获取模型原始输出（logits）
                prob = torch.softmax(output, dim=1)  # 转换为类别概率分布
                pred = torch.argmax(output, dim=1)  # 取概率最大的类别作为预测结果

                # 累加正确样本数和总样本数
                test_acc += torch.sum(pred == y).item()
                test_num += y.size(0)

                # 处理标签和概率，用于AUC计算
                y_np = y.detach().cpu().numpy()  # 标签转为NumPy数组（取消梯度跟踪）
                nc = self.num_classes  # 类别数
                lb = label_binarize(y_np, classes=np.arange(nc))  # 标签二值化（适配多分类AUC）
                y_true.append(lb)

                prob_np = prob.detach().cpu().numpy()  # 概率转为NumPy数组
                y_prob.append(prob_np)

            # 拼接所有批次的标签和概率
            y_prob = np.concatenate(y_prob, axis=0)
            y_true = np.concatenate(y_true, axis=0)

            auc = 0.0
            if test_num > 0:
                try:
                    # 计算多分类AUC（micro平均，适配类别不平衡场景）
                    auc = metrics.roc_auc_score(y_true, y_prob, average='micro')
                except ValueError:
                    # 异常处理：测试集仅含单一类别时，AUC无法计算，默认返回1.0（理论最优）
                    auc = 1.0

        return test_acc, test_num, auc

    def train_metrics(self):
        """
        评估客户端本地模型在训练集上的拟合程度，返回总损失和总样本数。
        :return: losses（所有训练样本的总损失）、train_num（总训练样本数）
        """
        trainloader = self.load_train_data()  # 加载训练集

        train_num = 0  # 累计训练样本总数
        losses = 0  # 累计总损失（损失值×样本数，避免批次大小影响）

        with torch.no_grad():  # 关闭梯度计算，仅计算损失
            for x, y in trainloader:
                # 数据移至设备（适配文本和图像数据）
                if isinstance(x, list):
                    x = [part.to(self.device) for part in x]
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                output = self.model(x)  # 前向传播
                loss = self.loss(output, y)  # 计算批次平均损失

                # 累加总样本数和总损失（还原为批次总损失：平均损失×样本数）
                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        return losses, train_num

    def save_item(self, item, item_name, item_path=None):
        """
        将客户端的对象（如模型参数、评估指标）保存到本地磁盘，文件名含客户端ID（避免冲突）。
        :param item: 待保存的对象（如模型state_dict、损失列表）
        :param item_name: 对象名称（用于文件名，如"model_params"）
        :param item_path: 保存路径（可选，默认使用self.save_folder_name）
        """
        if item_path is None:
            item_path = self.save_folder_name  # 未指定路径时使用默认目录
        if not os.path.exists(item_path):
            os.makedirs(item_path)  # 路径不存在则自动创建
        # 文件名格式：client_<客户端ID>_<对象名称>.pt（标准化命名，避免多客户端冲突）
        save_path = os.path.join(item_path, f"client_{self.id}_{item_name}.pt")
        torch.save(item, save_path)  # 保存对象（支持PyTorch张量、字典等类型）

    def load_item(self, item_name, item_path=None):
        """
        从本地磁盘加载之前保存的对象（如模型参数、评估指标）。
        :param item_name: 保存时的对象名称（对应save_item的item_name）
        :param item_path: 加载路径（可选，默认使用self.save_folder_name）
        :return: 加载的对象（与保存时类型一致）
        """
        if item_path is None:
            item_path = self.save_folder_name  # 未指定路径时使用默认目录
        # 拼接加载路径（与save_item的命名规则一致）
        load_path = os.path.join(item_path, f"client_{self.id}_{item_name}.pt")
        return torch.load(load_path)  # 加载对象并返回