import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import csv, json
import numpy as np
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchvision.utils import save_image
from tqdm import tqdm
from .model import build
from .data import loader, ROOT

def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    out=ROOT/'reports'/'evaluation'; out.mkdir(parents=True,exist_ok=True)
    fid=FrechetInceptionDistance(feature=2048,normalize=True,reset_real_features=False).to(device)
    inc=InceptionScore(normalize=True,splits=10).to(device)
    def image01(x): return ((x+1)/2).clamp(0,1)
    real=[]
    with torch.inference_mode():
        for x,_ in tqdm(loader('test',64),desc='Test real features'):
            x=image01(x); fid.update(x.to(device),real=True); real.append(x)
        real=torch.cat(real)
        def diversity(x):
            rng=torch.Generator().manual_seed(123)
            a=torch.randint(len(x),(5000,),generator=rng); b=(a+torch.randint(1,len(x),(5000,),generator=rng))%len(x)
            return float((x[a]-x[b]).abs().mean())
        real_div=diversity(real); del real
        rows=[]
        for name in ('gan','dcgan','wgan-gp'):
            ck=torch.load(ROOT/'models'/f'{name}_best.pt',map_location='cpu',weights_only=False)
            g,_=build(name,ck['latent_dim']); g.load_state_dict(ck['generator']); g.to(device).eval()
            rng=torch.Generator(device=device).manual_seed(2026); images=[]
            for i in tqdm(range(0,10000,64),desc=name):
                x=image01(g(torch.randn(min(64,10000-i),ck['latent_dim'],device=device,generator=rng)))
                fid.update(x,real=False); inc.update(x); images.append(x.cpu())
            x=torch.cat(images); score,std=inc.compute(); div=diversity(x)
            unique=len(torch.unique((x*255).round().to(torch.uint8).flatten(1),dim=0))
            row=dict(model=name,epoch=ck['epoch'],validation_fid=ck['fid'],test_fid=float(fid.compute()),inception_score=float(score),inception_std=float(std),pixel_diversity=div,real_pixel_diversity=real_div,diversity_ratio=div/real_div,exact_duplicates=10000-unique,n=10000)
            rows.append(row); print(json.dumps(row,indent=2)); save_image(x[:64],out/f'{name}_samples.png',nrow=8)
            fid.reset(); inc.reset()
            with (out/'metrics.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
            del x,images,g
    print('EVALUATION COMPLETED:',out)
if __name__=='__main__': main()
