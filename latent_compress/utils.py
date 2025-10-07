from typing import Any, List, Optional, Union, Dict, Mapping, cast
import os
import torch
from torch import Tensor
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import re
from compressai.registry import OPTIMIZERS, register_optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau


def net_non_aux_optimizer(
    net: nn.Module, conf: Mapping[str, Any]
) -> Dict[str, optim.Optimizer]:
    """Returns optimizer for net loss."""
    parameters = {
        "net": {name
                 for name, param in net.named_parameters() 
                if param.requires_grad and not name.endswith(".quantiles")
                },
    }

    params_dict = dict(net.named_parameters())

    def make_optimizer(key):
        kwargs = dict(conf[key])
        del kwargs["type"]
        params = (params_dict[name] for name in sorted(parameters[key]))
        return OPTIMIZERS[conf[key]["type"]](params, **kwargs)

    optimizer = {key: make_optimizer(key) for key in ["net"]}

    return cast(Dict[str, optim.Optimizer], optimizer)

class TriplaneDataset(Dataset):
    def __init__(self, root_dir, split='train', target_lamda='0.002'):
        assert split in ['train', 'test']
        self.root_dir = root_dir
        self.split = split
        self.target_lamda = str(target_lamda)
        self.file_list = []
        self.meta_list = []
        self.shapes = []

        all_files = sorted([
            f for f in os.listdir(root_dir)
            if f.endswith('.pt') and re.match(r'^.+_.+_.+\.pt$', f)
        ])

        for fname in all_files:
            dataset, scene, lamda = fname[:-3].split('_')
            if (split == 'test' and lamda == self.target_lamda) or \
               (split == 'train' and lamda != self.target_lamda):
                self.file_list.append(fname)
                self.meta_list.append({
                    'filename': fname,
                    'dataset': dataset,
                    'scene': scene,
                    'lamda': lamda
                })
                if not self.shapes:
                    sample = torch.load(os.path.join(root_dir, fname))
                    assert sample.ndim == 4 and sample.shape[0] == 15
                    N, C, H, W = sample.shape
                    self.shapes = (N, C, H, W)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        fname = self.file_list[idx]
        path = os.path.join(self.root_dir, fname)
        tensor = torch.load(path)  # [15, C, H, W]
        return tensor

class RateLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, output, target):
        N, C, H, W = target
        out = {}
        num_params = N * C * H * W

        out['bit_loss'] = sum(
            (-torch.log2(likelihoods).sum() / num_params)
            for likelihoods in output["likelihoods"].values()
        )
        return out

class IndexedReduceLROnPlateau(ReduceLROnPlateau):
    """
    自定义ReduceLROnPlateau调度器，仅作用于指定的参数组索引
    
    Args:
        optimizer: 优化器实例
        param_group_indices: 要作用的参数组索引列表（如[0, 2]）
        mode: 监控模式，'min'（指标越小越好）或'max'（指标越大越好）
        factor: 学习率衰减因子（lr = lr * factor）
        patience: 指标未改善的轮数阈值，超过后衰减学习率
        threshold: 指标改善的最小阈值
        ... 其他参数同原ReduceLROnPlateau
    """
    def __init__(
        self,
        optimizer,
        param_group_indices: List[int],
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        threshold_mode: str = "rel",
        cooldown: int = 0,
        min_lr: Union[float, List[float]] = 0,
        eps: float = 1e-8,
        verbose: bool = False,
    ):
        super().__init__(
            optimizer, mode, factor, patience, threshold,
            threshold_mode, cooldown, min_lr, eps, verbose
        )
        # 验证参数组索引有效性
        for idx in param_group_indices:
            if idx < 0 or idx >= len(optimizer.param_groups):
                raise ValueError(f"参数组索引 {idx} 超出范围（共 {len(optimizer.param_groups)} 个组）")
        self.param_group_indices = param_group_indices

    def _reduce_lr(self, epoch):
        """重写父类方法，仅对指定索引的参数组衰减学习率"""
        for i, param_group in enumerate(self.optimizer.param_groups):
            # 只处理指定索引的参数组
            if i not in self.param_group_indices:
                continue
                
            old_lr = float(param_group['lr'])
            new_lr = max(old_lr * self.factor, self.min_lrs[i])
            if old_lr - new_lr > self.eps:
                param_group['lr'] = new_lr
                if self.verbose:
                    print(f"Epoch {epoch}: 第{i}组参数学习率从 {old_lr:.6f} 调整为 {new_lr:.6f}")