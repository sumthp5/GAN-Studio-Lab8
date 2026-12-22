import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.utils import save_image
from torchmetrics.image.fid import FrechetInceptionDistance
import yaml
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import build
from .data import loader, ROOT

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['gan','dcgan','wgan-gp'],required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    c=yaml.safe_load((ROOT/'configs/gan.yaml').read_text()); seed=c['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); w=a.model=='wgan-gp'; z=c['latent_dim']; batch=c['batch_size']; out=ROOT/'reports'/('smoke' if a.smoke else a.model); out.mkdir(parents=True,exist_ok=True); weights=ROOT/'models'; weights.mkdir(exist_ok=True)
    g,d=build(a.model,z); g.to(device); d.to(device); lr=c['wgan_learning_rate'] if w else c['learning_rate']; betas=(0.,.9) if w else (.5,.999); og=torch.optim.Adam(g.parameters(),lr=lr,betas=betas); od=torch.optim.Adam(d.parameters(),lr=lr,betas=betas); bce=nn.BCEWithLogitsLoss(); sg=torch.optim.lr_scheduler.ReduceLROnPlateau(og,patience=4); sd=torch.optim.lr_scheduler.ReduceLROnPlateau(od,patience=4)
    train=loader('train',batch,seed); val=loader('val',batch,seed); fixed=torch.randn(64,z,device=device); best=float('inf'); stale=0; rows=[]; start=time.perf_counter(); print('Device:',device,'Generator parameters:',sum(x.numel() for x in g.parameters()),'Discriminator parameters:',sum(x.numel() for x in d.parameters()))
    (out/'config.yaml').write_text(yaml.safe_dump(dict(c,model=a.model,smoke=a.smoke)))
    fid=None if a.smoke else FrechetInceptionDistance(feature=2048,normalize=True,reset_real_features=False).to(device)
    def image01(x): return ((x+1)/2).clamp(0,1)
    if fid is not None:
        for x,_ in tqdm(val,desc='Real FID features'): fid.update(image01(x.to(device)),real=True)
    for epoch in range(1,2 if a.smoke else c['epochs']+1):
        g.train(); d.train(); dl=[]; gl=[]
        for i,(x,_) in enumerate(tqdm(train,desc=f'{a.model} epoch {epoch}')):
            x=x.to(device); n=len(x); fake=g(torch.randn(n,z,device=device)).detach(); od.zero_grad(set_to_none=True); r=d(x); f=d(fake)
            if w:
                alpha=torch.rand(n,1,1,1,device=device); mix=(alpha*x+(1-alpha)*fake).requires_grad_(True); grad=torch.autograd.grad(d(mix).sum(),mix,create_graph=True)[0]; loss=f.mean()-r.mean()+c['gp_lambda']*((grad.flatten(1).norm(2,dim=1)-1)**2).mean()
            else: loss=(bce(r,torch.ones_like(r))+bce(f,torch.zeros_like(f)))/2
            loss.backward(); od.step(); dl.append(loss.item())
            if not w or (i+1)%c['critic_steps']==0:
                d.requires_grad_(False); og.zero_grad(set_to_none=True); score=d(g(torch.randn(n,z,device=device))); loss_g=-score.mean() if w else bce(score,torch.ones_like(score)); loss_g.backward(); og.step(); d.requires_grad_(True); gl.append(loss_g.item())
            if a.smoke and i>=5: break
        g.eval(); d.eval(); vd=[]; vg=[]; rng=torch.Generator(device=device).manual_seed(seed+1)
        with torch.no_grad():
            save_image(image01(g(fixed)),out/f'epoch_{epoch:03}.png',nrow=8)
            for i,(x,_) in enumerate(val):
                x=x.to(device); fake=g(torch.randn(len(x),z,device=device,generator=rng)); r=d(x); f=d(fake); vd.append((f.mean()-r.mean() if w else (bce(r,torch.ones_like(r))+bce(f,torch.zeros_like(f)))/2).item()); vg.append((-f.mean() if w else bce(f,torch.ones_like(f))).item())
                if fid is not None: fid.update(image01(fake),real=False)
                if a.smoke: break
        value=float(fid.compute()) if fid is not None else float('nan')
        if fid is not None: fid.reset(); sg.step(value); sd.step(value)
        row=dict(epoch=epoch,d_loss=np.mean(dl),g_loss=np.mean(gl),val_d_loss=np.mean(vd),val_g_loss=np.mean(vg),fid=value,seconds=time.perf_counter()-start,lr=og.param_groups[0]['lr']); rows.append(row); print(row)
        with (out/'history.csv').open('w',newline='') as f: writer=csv.DictWriter(f,fieldnames=row.keys()); writer.writeheader(); writer.writerows(rows)
        if a.smoke: print('SMOKE TEST PASSED'); return
        checkpoint=dict(model=a.model,latent_dim=z,generator=g.state_dict(),discriminator=d.state_dict(),optimizer_g=og.state_dict(),optimizer_d=od.state_dict(),epoch=epoch,fid=value,config=c)
        torch.save(checkpoint,weights/f'{a.model}_last.pt')
        if value<best: best=value; stale=0; torch.save(checkpoint,weights/f'{a.model}_best.pt')
        else: stale+=1
        fig,ax=plt.subplots(1,2,figsize=(11,4));
        for key in ['d_loss','g_loss','val_d_loss','val_g_loss']: ax[0].plot([r['epoch'] for r in rows],[r[key] for r in rows],label=key)
        ax[0].legend(); ax[0].set_xlabel('Epoch'); ax[1].plot([r['epoch'] for r in rows],[r['fid'] for r in rows]); ax[1].set_title('Validation FID'); ax[1].set_xlabel('Epoch'); fig.tight_layout(); fig.savefig(out/'curves.png'); plt.close(fig)
        if stale>=c['patience']: print('Early stopping'); break
        if time.perf_counter()-start>=6*3600: print('Time budget reached'); break
if __name__=='__main__': main()
