import torch
import os
import numpy as np
import h5py
import copy
import time
import random
from utils.data_utils import read_client_data
from utils.dlg import DLG


class Server(object):
    def __init__(self, args, times):
        """
        初始化联邦学习服务器的核心属性，包括配置参数、模型、客户端管理、训练参数及结果存储等。
        :param args: 全局配置参数（如数据集、模型、训练轮次等）
        :param times: 实验重复次数（用于区分多次实验结果）
        """
        # 设置核心属性
        self.args = args
        self.device = args.device  # 计算设备（CPU/GPU）
        self.dataset = args.dataset  # 数据集名称
        self.num_classes = args.num_classes  # 分类任务的类别数
        self.global_rounds = args.global_rounds  # 全局训练轮次
        self.local_epochs = args.local_epochs  # 客户端本地训练轮次
        self.batch_size = args.batch_size  # 批处理大小
        self.learning_rate = args.local_learning_rate  # 客户端学习率
        self.global_model = copy.deepcopy(args.model)  # 全局模型（深拷贝避免引用关联）
        self.num_clients = args.num_clients  # 客户端总数
        self.join_ratio = args.join_ratio  # 每轮参与训练的客户端比例
        self.random_join_ratio = args.random_join_ratio  # 是否启用随机参与数量模式
        self.num_join_clients = int(self.num_clients * self.join_ratio)  # 固定参与客户端数量（比例计算）
        self.current_num_join_clients = self.num_join_clients  # 本轮实际参与的客户端数量
        self.few_shot = args.few_shot  # 是否为小样本场景
        self.algorithm = args.algorithm  # 联邦学习算法
        self.time_select = args.time_select  # 是否基于时间筛选客户端
        self.goal = args.goal  # 实验目标
        self.time_threthold = args.time_threthold  # 客户端超时阈值（用于筛选有效客户端）
        self.save_folder_name = args.save_folder_name  # 结果保存路径
        self.top_cnt = args.top_cnt  # 用于判断训练终止的顶部样本数
        self.auto_break = args.auto_break  # 是否自动终止训练

        self.clients = []  # 存储所有客户端实例
        self.selected_clients = []  # 本轮选中的客户端
        self.train_slow_clients = []  # 标记训练慢的客户端（布尔列表）
        self.send_slow_clients = []  # 标记发送慢的客户端（布尔列表）

        self.uploaded_weights = []  # 客户端上传模型的权重（基于样本数）
        self.uploaded_ids = []  # 上传模型的客户端ID
        self.uploaded_models = []  # 客户端上传的模型

        self.rs_test_acc = []  # 测试准确率的历史记录
        self.rs_test_auc = []  # 测试AUC的历史记录
        self.rs_train_loss = []  # 训练损失的历史记录

        self.times = times  # 实验次数
        self.eval_gap = args.eval_gap  # 评估间隔
        self.client_drop_rate = args.client_drop_rate  # 客户端掉线率（模拟客户端故障）
        self.train_slow_rate = args.train_slow_rate  # 训练慢客户端的比例
        self.send_slow_rate = args.send_slow_rate  # 发送慢客户端的比例

        self.dlg_eval = args.dlg_eval  # 是否启用DLG隐私评估
        self.dlg_gap = args.dlg_gap  # DLG评估间隔
        self.batch_num_per_client = args.batch_num_per_client  # 每客户端用于DLG的批次数

        self.num_new_clients = args.num_new_clients  # 新加入的客户端数量
        self.new_clients = []  # 存储新客户端实例
        self.eval_new_clients = False  # 是否评估新客户端
        self.fine_tuning_epoch_new = args.fine_tuning_epoch_new  # 新客户端微调轮次

    def set_clients(self, clientObj):
        """
        初始化所有客户端实例，绑定本地训练/测试数据、慢客户端标记，并添加到服务器客户端列表。
        :param clientObj: 客户端类
        """
        # 遍历客户端ID、训练慢标记、发送慢标记，初始化客户端
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            # 加载客户端i的训练数据和测试数据
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            # 创建客户端实例
            client = clientObj(self.args,
                               id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data),
                               train_slow=train_slow,
                               send_slow=send_slow)
            self.clients.append(client)  # 添加到客户端列表

    def select_slow_clients(self, slow_rate):
        """
        按指定比例随机选择慢客户端，生成布尔标记列表（True表示慢客户端）。
        :param slow_rate: 慢客户端的比例（0~1）
        :return: 长度为客户端总数的布尔列表，标记慢客户端
        """
        slow_clients = [False for _ in range(self.num_clients)]  # 初始化：默认均为正常客户端
        idx = [i for i in range(self.num_clients)]  # 所有客户端ID
        # 按比例随机选择慢客户端ID
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True  # 标记为慢客户端
        return slow_clients

    def set_slow_clients(self):
        """
        调用select_slow_clients方法，分别生成训练慢和发送慢的客户端标记列表，赋值给服务器属性。
        """
        self.train_slow_clients = self.select_slow_clients(self.train_slow_rate)  # 训练慢客户端列表
        self.send_slow_clients = self.select_slow_clients(self.send_slow_rate)  # 发送慢客户端列表

    def select_clients(self):
        """
        选择本轮参与训练的客户端，支持固定数量或随机数量模式（基于random_join_ratio配置）。
        :return: 选中的客户端实例列表
        """
        if self.random_join_ratio:
            # 随机数量模式：从[num_join_clients, num_clients]中随机选择参与数量
            self.current_num_join_clients = np.random.choice(
                range(self.num_join_clients, self.num_clients + 1), 1, replace=False
            )[0]
        else:
            # 固定数量模式：使用预设的参与数量
            self.current_num_join_clients = self.num_join_clients
        # 从所有客户端中随机选择指定数量的客户端
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))
        return selected_clients

    def send_models(self):
        """
        将当前全局模型下发给所有客户端，并记录客户端的模型接收时间成本。
        """
        assert (len(self.clients) > 0), "客户端列表为空，无法下发模型"

        for client in self.clients:
            start_time = time.time()  # 记录发送开始时间
            # 将全局模型参数复制到客户端本地模型
            client.set_parameters(self.global_model)
            # 记录发送时间成本（双向通信，乘以2）
            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        """
        接收选中客户端上传的模型，过滤掉超时客户端，计算各客户端的权重（基于训练样本数）。
        """
        assert (len(self.selected_clients) > 0), "未选中客户端，无法接收模型"

        # 模拟客户端掉线：随机保留部分客户端（排除掉线客户端）
        active_clients = random.sample(
            self.selected_clients, int((1 - self.client_drop_rate) * self.current_num_join_clients)
        )

        self.uploaded_ids = []  # 重置上传客户端ID列表
        self.uploaded_weights = []  # 重置客户端权重列表
        self.uploaded_models = []  # 重置上传模型列表
        tot_samples = 0  # 总训练样本数

        for client in active_clients:
            # 计算客户端平均时间成本（训练+发送）
            try:
                client_time_cost = (client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] +
                                    client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds'])
            except ZeroDivisionError:
                client_time_cost = 0  # 首次参与时时间成本为0

            # 筛选未超时的客户端
            if client_time_cost <= self.time_threshold:
                tot_samples += client.train_samples  # 累加训练样本数
                self.uploaded_ids.append(client.id)  # 记录客户端ID
                self.uploaded_weights.append(client.train_samples)  # 暂存样本数（后续归一化）
                self.uploaded_models.append(client.model)  # 记录上传的模型

        # 归一化权重（样本数占比）
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        """
        聚合客户端上传的模型参数，生成新的全局模型。
        """
        assert (len(self.uploaded_models) > 0), "无上传模型，无法聚合"

        # 初始化全局模型为第一个上传模型的深拷贝
        self.global_model = copy.deepcopy(self.uploaded_models[0])
        # 全局模型参数清零
        for param in self.global_model.parameters():
            param.data.zero_()

        # 按权重累加所有客户端的模型参数
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def add_parameters(self, w, client_model):
        """
        辅助聚合的工具方法：将单个客户端的模型参数按权重累加到全局模型。
        :param w: 客户端的权重（样本数占比）
        :param client_model: 客户端上传的模型
        """
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            # 全局参数 += 客户端参数 * 权重
            server_param.data += client_param.data.clone() * w

    def save_global_model(self):
        """
        将当前全局模型保存到指定路径（models/数据集名称/算法_server.pt）。
        """
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)  # 路径不存在则创建
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        torch.save(self.global_model, model_path)  # 保存模型

    def load_model(self):
        """
        从指定路径加载已保存的全局模型（models/数据集名称/算法_server.pt）。
        """
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        assert (os.path.exists(model_path)), "模型文件不存在"
        self.global_model = torch.load(model_path)  # 加载模型

    def model_exists(self):
        """
        检查指定路径下的全局模型文件是否存在。
        :return: 布尔值，True表示模型文件存在
        """
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        return os.path.exists(model_path)

    def save_results(self):
        """
        将训练过程中的评估结果（测试准确率、AUC、训练损失）保存到HDF5文件（../results/路径下）。
        """
        algo = self.dataset + "_" + self.algorithm  # 文件名前缀（数据集+算法）
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)  # 路径不存在则创建

        if len(self.rs_test_acc):  # 若有评估结果
            # 文件名：数据集_算法_目标_实验次数.h5
            algo = algo + "_" + self.goal + "_" + str(self.times)
            file_path = result_path + "{}.h5".format(algo)
            print("结果保存路径: " + file_path)

            # 写入HDF5文件
            with h5py.File(file_path, 'w') as hf:
                hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
                hf.create_dataset('rs_test_auc', data=self.rs_test_auc)
                hf.create_dataset('rs_train_loss', data=self.rs_train_loss)

    def save_item(self, item, item_name):
        """
        将服务器的某个对象（如中间结果、模型参数）保存到指定文件夹，文件名含服务器标识。
        :param item: 待保存的对象（如模型、列表）
        :param item_name: 保存的对象名称（用于文件名）
        """
        if not os.path.exists(self.save_folder_name):
            os.makedirs(self.save_folder_name)  # 路径不存在则创建
        # 保存路径：save_folder_name/server_对象名称.pt
        torch.save(item, os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def load_item(self, item_name):
        """
        从指定文件夹加载服务器之前保存的对象。
        :param item_name: 待加载的对象名称（对应保存时的item_name）
        :return: 加载的对象
        """
        return torch.load(os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def test_metrics(self):
        """
        计算所有客户端（或新客户端，若启用）在测试集上的性能指标（正确样本数、总样本数、AUC）。
        :return: 客户端ID列表、各客户端样本数、正确样本数、AUC值
        """
        # 若启用新客户端评估，先微调新客户端并返回其测试指标
        if self.eval_new_clients and self.num_new_clients > 0:
            self.fine_tuning_new_clients()
            return self.test_metrics_new_clients()

        # 计算原有客户端的测试指标
        num_samples = []  # 各客户端测试样本数
        tot_correct = []  # 各客户端正确预测数
        tot_auc = []  # 各客户端AUC值（加权样本数）
        for c in self.clients:
            ct, ns, auc = c.test_metrics()  # 调用客户端的test_metrics方法
            tot_correct.append(ct * 1.0)
            tot_auc.append(auc * ns)  # AUC加权样本数（便于后续平均）
            num_samples.append(ns)

        ids = [c.id for c in self.clients]  # 客户端ID列表
        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        """
        计算所有客户端在训练集上的损失指标。
        :return: 客户端ID列表、各客户端样本数、总损失
        """
        # 若启用新客户端评估，返回占位值（仅评估新客户端时用）
        if self.eval_new_clients and self.num_new_clients > 0:
            return [0], [1], [0]

        # 计算原有客户端的训练损失
        num_samples = []  # 各客户端训练样本数
        losses = []  # 各客户端总损失
        for c in self.clients:
            cl, ns = c.train_metrics()  # 调用客户端的train_metrics方法
            num_samples.append(ns)
            losses.append(cl * 1.0)

        ids = [c.id for c in self.clients]  # 客户端ID列表
        return ids, num_samples, losses

    def evaluate(self, acc=None, loss=None):
        """
        综合评估全局模型性能：计算平均测试准确率、AUC、训练损失，打印结果并记录到历史列表。
        :param acc: 外部传入的准确率列表（可选，用于临时存储）
        :param loss: 外部传入的损失列表（可选，用于临时存储）
        """
        # 获取测试和训练指标
        stats = self.test_metrics()
        stats_train = self.train_metrics()

        # 计算平均测试准确率、AUC和训练损失（加权样本数）
        test_acc = sum(stats[2]) * 1.0 / sum(stats[1])
        test_auc = sum(stats[3]) * 1.0 / sum(stats[1])
        train_loss = sum(stats_train[2]) * 1.0 / sum(stats_train[1])
        # 各客户端的准确率和AUC（用于计算标准差）
        accs = [a / n for a, n in zip(stats[2], stats[1])]
        aucs = [a / n for a, n in zip(stats[3], stats[1])]

        # 记录结果到历史列表（或外部传入的列表）
        if acc is None:
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(test_acc)

        if loss is None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)

        # 打印评估结果
        print("平均训练损失: {:.4f}".format(train_loss))
        print("平均测试准确率: {:.4f}".format(test_acc))
        print("平均测试AUC: {:.4f}".format(test_auc))
        print("测试准确率标准差: {:.4f}".format(np.std(accs)))
        print("测试AUC标准差: {:.4f}".format(np.std(aucs)))

    def print_(self, test_acc, test_auc, train_loss):
        """
        格式化打印评估结果（平均测试准确率、AUC、训练损失）。
        :param test_acc: 平均测试准确率
        :param test_auc: 平均测试AUC
        :param train_loss: 平均训练损失
        """
        print("平均测试准确率: {:.4f}".format(test_acc))
        print("平均测试AUC: {:.4f}".format(test_auc))
        print("平均训练损失: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        """
        检查训练是否达到终止条件：基于性能指标的稳定性（如顶部准确率、标准差）。
        :param acc_lss: 性能指标列表（如准确率、损失）
        :param top_cnt: 顶部样本数（用于判断是否稳定在顶部）
        :param div_value: 标准差阈值（用于判断波动是否足够小）
        :return: 布尔值，True表示满足终止条件
        """
        for acc_ls in acc_lss:
            if top_cnt is not None and div_value is not None:
                # 条件1：当前指标在历史顶部top_cnt之外（已稳定）
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                # 条件2：最近top_cnt个指标的标准差小于阈值（波动小）
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if not (find_top and find_div):
                    return False
            elif top_cnt is not None:
                # 仅判断是否稳定在顶部
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if not find_top:
                    return False
            elif div_value is not None:
                # 仅判断波动是否足够小
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if not find_div:
                    return False
            else:
                raise NotImplementedError("至少需指定top_cnt或div_value")
        return True

    def call_dlg(self, R):
        """
        使用DLG（Deep Leakage from Gradients）梯度反演攻击评估隐私泄露风险，计算PSNR值。
        :param R: 当前全局训练轮次（用于日志或保存）
        """
        cnt = 0  # 有效PSNR计数
        psnr_val = 0  # 累计PSNR值

        # 遍历上传模型的客户端，计算梯度反演效果
        for cid, client_model in zip(self.uploaded_ids, self.uploaded_models):
            client_model.eval()  # 模型切换为评估模式
            # 计算全局模型与客户端模型的参数差（即客户端上传的梯度近似）
            origin_grad = []
            for gp, pp in zip(self.global_model.parameters(), client_model.parameters()):
                origin_grad.append(gp.data - pp.data)

            # 获取客户端的训练数据和模型输出（用于反演）
            target_inputs = []
            trainloader = self.clients[cid].load_train_data()
            with torch.no_grad():
                for i, (x, y) in enumerate(trainloader):
                    if i >= self.batch_num_per_client:  # 限制批次数
                        break
                    # 数据移至设备
                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)
                    output = client_model(x)  # 模型输出
                    target_inputs.append((x, output))  # 存储（输入, 输出）对

            # 执行DLG反演，计算PSNR
            d = DLG(client_model, origin_grad, target_inputs)
            if d is not None:
                psnr_val += d
                cnt += 1

        # 打印平均PSNR（评估隐私泄露风险）
        if cnt > 0:
            print(f'PSNR值: {psnr_val / cnt:.2f} dB')  # PSNR越高，隐私泄露风险越大
        else:
            print('PSNR计算错误')

    def set_new_clients(self, clientObj):
        """
        初始化新加入的客户端实例（用于联邦学习中的动态客户端场景），绑定数据并添加到新客户端列表。
        :param clientObj: 客户端类（如Client）
        """
        # 新客户端ID从原有客户端总数开始编号
        for i in range(self.num_clients, self.num_clients + self.num_new_clients):
            # 加载新客户端的训练和测试数据
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            # 创建新客户端实例（默认非慢客户端）
            client = clientObj(self.args,
                               id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data),
                               train_slow=False,
                               send_slow=False)
            self.new_clients.append(client)  # 添加到新客户端列表

    def fine_tuning_new_clients(self):
        """
        对新客户端进行微调：基于当前全局模型，使用新客户端本地数据训练少量轮次，使其适应新数据。
        """
        for client in self.new_clients:
            # 加载当前全局模型作为初始化
            client.set_parameters(self.global_model)
            # 初始化优化器和损失函数
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()  # 加载新客户端训练数据
            client.model.train()  # 模型切换为训练模式

            # 微调指定轮次
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    # 数据移至设备
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    # 前向传播与反向更新
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    def test_metrics_new_clients(self):
        """
        计算新客户端在测试集上的性能指标（正确样本数、总样本数、AUC）。
        :return: 新客户端ID列表、各客户端样本数、正确样本数、AUC值
        """
        num_samples = []  # 各新客户端测试样本数
        tot_correct = []  # 各新客户端正确预测数
        tot_auc = []  # 各新客户端AUC值（加权样本数）
        for c in self.new_clients:
            ct, ns, auc = c.test_metrics()  # 调用客户端的test_metrics方法
            tot_correct.append(ct * 1.0)
            tot_auc.append(auc * ns)  # AUC加权样本数
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]  # 新客户端ID列表
        return ids, num_samples, tot_correct, tot_auc