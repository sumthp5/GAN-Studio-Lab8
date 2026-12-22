from pathlib import Path
import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, Subset
ROOT=Path(__file__).resolve().parents[1]
def loader(split,batch,seed=42):
    ids=np.load(ROOT/'data/splits.npz')[split]
    ops=[transforms.RandomHorizontalFlip()] if split=='train' else []
    ops += [transforms.ToTensor(),transforms.Normalize((.5,)*3,(.5,)*3)]
    ds=CIFAR10(ROOT/'data',train=split!='test',download=False,transform=transforms.Compose(ops))
    return DataLoader(Subset(ds,ids.tolist()),batch_size=batch,shuffle=split=='train',drop_last=split=='train',num_workers=0,pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed))
