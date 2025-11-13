import os
import ujson
import numpy as np
import gc
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from PIL import Image


batch_size = 10  # 数据加载的批大小
train_ratio = 0.75  # 训练集占比（合并原始训练集和测试集后手动拆分）
alpha = 0.1  # Dirichlet分布参数（exdir策略时为100）

def check(config_path, train_path, test_path, num_clients, niid=False, balance=True, partition=None):
    """
    检查指定配置的数据集是否已生成，避免重复划分。
    若配置（客户端数、是否NIID、平衡与否等）完全匹配且文件存在，返回True；否则返回False并创建存储目录。
    :param config_path: 配置文件路径（记录数据集划分参数）
    :param train_path: 训练集存储路径前缀（如"../dataset/mnist/train/client_"）
    :param test_path: 测试集存储路径前缀
    :param num_clients: 客户端总数
    :param niid: 是否为非独立同分布（True=NIID，False=IID）
    :param balance: 客户端间数据是否平衡（True=每个客户端样本数相近）
    :param partition: 数据划分策略（pat/dir/exdir）
    :return: 布尔值，True表示数据集已生成，False表示需重新划分
    """
    # check existing dataset
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = ujson.load(f)
        if config['num_clients'] == num_clients and \
           config['non_iid'] == niid and \
           config['balance'] == balance and \
           config['partition'] == partition and \
           config['alpha'] == alpha and \
           config['batch_size'] == batch_size:
           print('\nDataset already generated.\n')
           return True

    dir_path = os.path.dirname(train_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    dir_path = os.path.dirname(test_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    return False

def separate_data(data, num_clients, num_classes, niid=False, balance=False, partition=None, class_per_client=None):
    """
    按指定策略将全局数据集分配给多个客户端，支持IID（pat策略）和NIID（dir/exdir策略），支持平衡/不平衡划分。
    :param data: 全局数据集（元组，格式为(数据集特征, 数据集标签)）
    :param num_clients: 客户端总数
    :param num_classes: 数据集类别数
    :param niid: 是否为非独立同分布（True=NIID，False=IID）
    :param balance: 客户端间数据是否平衡（True=样本数相近）
    :param partition: 划分策略（pat=IID均分，dir=Dirichlet分布NIID，exdir=扩展Dirichlet分布NIID）
    :param class_per_client: 每个客户端分配的类别数（仅pat/exdir策略使用）
    :return: X（各客户端特征列表）、y（各客户端标签列表）、statistic（各客户端标签统计）
    """
    X = [[] for _ in range(num_clients)]  # 存储每个客户端的特征
    y = [[] for _ in range(num_clients)]  # 存储每个客户端的标签
    statistic = [[] for _ in range(num_clients)]  # 存储每个客户端的标签分布（(类别, 样本数)）

    dataset_content, dataset_label = data
    # guarantee that each client must have at least batch of data for testing
    least_samples = int(min(batch_size / (1 - train_ratio), len(dataset_label) / num_clients / 2))

    dataidx_map = {}  # 记录每个客户端对应的全局数据索引

    if not niid:
        partition = 'pat'
        class_per_client = num_classes

    if partition == 'pat':
        # IID划分策略：每个客户端分配所有类别，样本均匀分布
        idxs = np.array(range(len(dataset_label)))
        idx_for_each_class = []
        for i in range(num_classes):
            idx_for_each_class.append(idxs[dataset_label == i])

        class_num_per_client = [class_per_client for _ in range(num_clients)]
        for i in range(num_classes):
            selected_clients = []
            for client in range(num_clients):
                if class_num_per_client[client] > 0:
                    selected_clients.append(client)
            if len(selected_clients) == 0:
                break
            selected_clients = selected_clients[:int(np.ceil((num_clients / num_classes) * class_per_client))]

            num_all_samples = len(idx_for_each_class[i])
            num_selected_clients = len(selected_clients)
            num_per = num_all_samples / num_selected_clients
            if balance:
                num_samples = [int(num_per) for _ in range(num_selected_clients-1)]
            else:
                num_samples = np.random.randint(max(num_per / 10, least_samples / num_classes), num_per, num_selected_clients - 1).tolist()
            num_samples.append(num_all_samples-sum(num_samples))

            idx = 0
            for client, num_sample in zip(selected_clients, num_samples):
                if client not in dataidx_map.keys():
                    dataidx_map[client] = idx_for_each_class[i][idx:idx+num_sample]
                else:
                    dataidx_map[client] = np.append(dataidx_map[client], idx_for_each_class[i][idx:idx+num_sample], axis=0)
                idx += num_sample
                class_num_per_client[client] -= 1

    elif partition == "dir":
        # Dirichlet分布NIID划分策略：每个客户端的类别分布由Dirichlet分布生成
        # https://github.com/IBM/probabilistic-federated-neural-matching/blob/master/experiment.py
        min_size = 0
        K = num_classes
        N = len(dataset_label)

        try_cnt = 1
        while min_size < least_samples:
            if try_cnt > 1:
                print(f'Client data size does not meet the minimum requirement {least_samples}. Try allocating again for the {try_cnt}-th time.')

                idx_batch = [[] for _ in range(num_clients)]
                for k in range(K):
                    idx_k = np.where(dataset_label == k)[0]
                    np.random.shuffle(idx_k)
                    proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                    proportions = np.array([p * (len(idx_j) < N / num_clients) for p, idx_j in zip(proportions, idx_batch)])
                    proportions = proportions / proportions.sum()
                    proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                    idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k,proportions))]
                    min_size = min([len(idx_j) for idx_j in idx_batch])
                try_cnt += 1

                for j in range(num_clients):
                    dataidx_map[j] = idx_batch[j]

    elif partition == 'exdir':
        # 扩展Dirichlet分布NIID划分策略（来自https://arxiv.org/abs/2311.03154）
        r'''This strategy comes from https://arxiv.org/abs/2311.03154
                See details in https://github.com/TsingZ0/PFLlib/issues/139

                This version in PFLlib is slightly different from the original version 
                Some changes are as follows:
                n_nets -> num_clients, n_class -> num_classes
                '''
        C = class_per_client

        '''The first level: allocate labels to clients
        clientidx_map (dict, {label: clientidx}), e.g., C=2, num_clients=5, num_classes=10
            {0: [0, 1], 1: [1, 2], 2: [2, 3], 3: [3, 4], 4: [4, 5], 5: [5, 6], 6: [6, 7], 7: [7, 8], 8: [8, 9], 9: [9, 0]}
        '''
        min_size_per_local = 0
        # You can adjust the `min_require_size_per_label` to meet you requirements
        min_require_size_per_label = max(C * num_clients // num_classes // 2, 1)
        if min_require_size_per_label < 1:
            raise ValueError
        clientidx_map = {}
        while min_size_per_local < min_require_size_per_label:
            # initialize
            for k in range(num_classes):
                clientidx_map[k] = []
            # allocate
            for i in range(num_clients):
                labelidx = np.random.choice(range(num_classes), C, replace=False)
                for k in labelidx:
                    clientidx_map[k].append(i)
            min_size_per_local = min([len(clientidx_map[k]) for k in range(num_classes)])

        '''The second level: allocate data idx'''
        dataidx_map = {}
        y_train = dataset_label
        min_size = 0
        min_require_size = 10
        K = num_classes
        N = len(y_train)
        print("\n*****clientidx_map*****")
        print(clientidx_map)
        print("\n*****Number of clients per label*****")
        print([len(clientidx_map[i]) for i in range(len(clientidx_map))])

        # ensure per client' sampling size >= min_require_size (is set to 10 originally in [3])
        while min_size < min_require_size:
            idx_batch = [[] for _ in range(num_clients)]
            # for each class in the dataset
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                # Balance
                # Case 1 (original case in Dir): Balance the number of sample per client
                proportions = np.array([p * (len(idx_j) < N / num_clients and j in clientidx_map[k]) for j, (p, idx_j) in enumerate(zip(proportions, idx_batch))])
                # Case 2: Don't balance
                # proportions = np.array([p * (j in label_netidx_map[k]) for j, (p, idx_j) in enumerate(zip(proportions, idx_batch))])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                # process the remainder samples
                '''Note: Process the remainder data samples (yipeng, 2023-11-14).
                There are some cases that the samples of class k are not allocated completely, i.e., proportions[-1] < len(idx_k)
                In these cases, the remainder data samples are assigned to the last client in `clientidx_map[k]`.
                '''
                if proportions[-1] != len(idx_k):
                    for w in range(clientidx_map[k][-1], num_clients-1):
                        proportions[w] = len(idx_k)
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, [proportions]))]
                min_size = min([len(idx_j) for idx_j in idx_batch])
        for j in range(num_clients):
            np.random.shuffle(idx_batch[j])
            dataidx_map[j] = idx_batch[j]
    else:
        raise NotImplementedError

    # assign data：将全局数据按索引分配给对应客户端
    for client in range(num_clients):
        ixds = dataidx_map[client]
        X[client] = dataset_content[ixds]
        y[client] = dataset_label[ixds]

        for i in np.unique(y[client]):
            statistic[client].append((int(i), int(sum(y[client]==i))))

    del data
    # gc.collect()

    # 打印每个客户端的数据分布信息
    for client in range(num_clients):
        print(f"Client {client}\t Size of data: {len(X[client])}\t Labels: ", np.unique(y[client]))
        print(f"\t\t Samples of labels: ", [i for i in statistic[client]])
        print("-" * 50)
    # X记录了每个client拥有的数据的 原始内容 的下标
    # y记录了每个client拥有的数据的 标签 的下标
    # statistic记录了每个client拥有的数据的标签类型及数量
    return X, y, statistic

def split_data(X, y):
    """
    将每个客户端分配到的数据按train_ratio拆分为训练集和测试集。
    :param X: 各客户端的特征列表（separate_data的输出）
    :param y: 各客户端的标签列表（separate_data的输出）
    :return: train_data（各客户端训练集列表，元素为{'x':特征, 'y':标签}）、test_data（各客户端测试集列表）
    """
    # split dataser
    train_data, test_data = [], []
    num_samples = {'train':[], 'test':[]}

    for i in range(len(y)):
        X_train, X_test, y_train, y_test = train_test_split(
            X[i], y[i], train_size=train_ratio, shuffle=True
        )

        train_data.append({'x':X_train, 'y':y_train})
        num_samples['train'].append(len(y_train))
        test_data.append({'x':X_test, 'y':y_test})
        num_samples['test'].append(len(y_test))

    print("Total number of samples:", sum(num_samples['train'] + num_samples['test']))
    print("The number of train samples:", num_samples['train'])
    print("The number of test samples:", num_samples['test'])
    print()
    del X, y
    # gc.collect()

    return train_data, test_data

def save_file(config_path, train_path, test_path, train_data, test_data, num_clients,
              num_classes, statistic, niid=False, balance=True, partition=None):
    """
    将划分后的训练集、测试集及配置信息保存到指定路径，训练集/测试集按客户端ID命名（.npz格式）。
    :param config_path: 配置文件保存路径
    :param train_path: 训练集保存路径前缀
    :param test_path: 测试集保存路径前缀
    :param train_data: 各客户端训练集列表（split_data的输出）
    :param test_data: 各客户端测试集列表（split_data的输出）
    :param num_clients: 客户端总数
    :param num_classes: 类别数
    :param statistic: 各客户端标签统计（separate_data的输出）
    :param niid: 是否为NIID
    :param balance: 是否平衡
    :param partition: 划分策略
    """
    config = {
        'num_clients': num_clients,
        'num_classes': num_classes,
        'non_iid': niid,
        'balance': balance,
        'partition': partition,
        'Size of samples for labels in clients': statistic,
        'alpha': alpha,
        'batch_size': batch_size,
    }
    # gc.collect()
    print("Saving to disk.\n")

    # 保存各客户端训练集
    for idx, train_dict in enumerate(train_data):
        with open(train_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=train_dict)
    # 保存各客户端测试集
    for idx, test_dict in enumerate(test_data):
        with open(test_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=test_dict)
    # 保存配置文件
    with open(config_path, 'w') as f:
        ujson.dump(config, f)

    print("Finish generating dataset.\n")

class ImageDataset(Dataset):
    """
    PyTorch数据集类，用于加载图像数据集，支持从DataFrame读取文件名和标签，支持图像变换（transform）。
    """
    def __init__(self, dataframe, image_folder, transform=None):
        """
                Args:
                    dataframe (pd.DataFrame): DataFrame containing file names
                    image_folder (str): Path to the folder containing the images
                    transform (callable, optional): Optional transform to be applied to the image
                """
        self.dataframe = dataframe
        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        """返回数据集总样本数"""
        return len(self.dataframe)

    def __getitem__(self, idx):
        """按索引获取单个样本（图像+标签）"""
        # Get the file name from the DataFrame
        img_name = self.dataframe.iloc[idx]['file_name']
        img_label = self.dataframe.iloc[idx]['class']
        img_path = os.path.join(self.image_folder, img_name)

        # Load the image using PIL
        image = Image.open(img_path).convert('RGB')  # Ensure RGB if not grayscale

        if self.transform:
            image = self.transform(image)

        return image, img_label