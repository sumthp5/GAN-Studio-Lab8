import torch
from torch import nn

def build(kind, z=100):
    if kind == 'gan':
        g=nn.Sequential(nn.Linear(z,256),nn.LeakyReLU(.2),nn.Linear(256,512),nn.BatchNorm1d(512),nn.LeakyReLU(.2),nn.Linear(512,3072),nn.Tanh(),nn.Unflatten(1,(3,32,32)))
        d=nn.Sequential(nn.Flatten(),nn.Linear(3072,512),nn.LeakyReLU(.2),nn.Linear(512,256),nn.LeakyReLU(.2),nn.Linear(256,1),nn.Flatten(0))
    else:
        g=nn.Sequential(nn.Unflatten(1,(z,1,1)),nn.ConvTranspose2d(z,256,4,1,0,bias=False),nn.BatchNorm2d(256),nn.ReLU(),nn.ConvTranspose2d(256,128,4,2,1,bias=False),nn.BatchNorm2d(128),nn.ReLU(),nn.ConvTranspose2d(128,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.ConvTranspose2d(64,3,4,2,1),nn.Tanh())
        layers=[nn.Conv2d(3,64,4,2,1),nn.LeakyReLU(.2)]
        for a,b in [(64,128),(128,256)]:
            layers.append(nn.Conv2d(a,b,4,2,1))
            if kind=='dcgan': layers.append(nn.BatchNorm2d(b))
            layers.append(nn.LeakyReLU(.2))
        d=nn.Sequential(*layers,nn.Conv2d(256,1,4),nn.Flatten(0))
    def init(m):
        if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d,nn.Linear)):
            nn.init.normal_(m.weight,0,.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)):
            nn.init.normal_(m.weight,1,.02); nn.init.zeros_(m.bias)
    g.apply(init); d.apply(init)
    return g,d
