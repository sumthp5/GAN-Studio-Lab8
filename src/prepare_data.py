from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split
import hashlib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'reports' / 'eda'
OUT.mkdir(parents=True, exist_ok=True)
train = CIFAR10(DATA, train=True, download=True)
test = CIFAR10(DATA, train=False, download=True)
# Remove exact duplicate images, giving the official test set priority.
def digest(x):
    return hashlib.sha256(x.tobytes()).digest()
seen = set()
test_ids = []
for i, x in enumerate(test.data):
    h = digest(x)
    if h not in seen:
        seen.add(h); test_ids.append(i)
ids = []
for i, x in enumerate(train.data):
    h = digest(x)
    if h not in seen:
        seen.add(h); ids.append(i)
y = np.asarray(train.targets)
a, b = train_test_split(ids, test_size=0.1, random_state=42, stratify=y[ids])
np.savez(DATA / 'splits.npz', train=a, val=b, test=np.array(test_ids))
counts = pd.DataFrame({'class':train.classes, 'train':np.bincount(y[a], minlength=10), 'val':np.bincount(y[b], minlength=10), 'test':np.bincount(np.asarray(test.targets)[test_ids], minlength=10)})
counts.to_csv(OUT / 'class_counts.csv', index=False)
ax = counts.set_index('class').plot.bar(figsize=(11,5))
ax.set_ylabel('Images'); ax.set_title('CIFAR-10 class distribution'); plt.tight_layout(); plt.savefig(OUT / 'class_distribution.png', dpi=180); plt.close()
fig, axes = plt.subplots(2,5,figsize=(10,4))
for c, ax in enumerate(axes.flat):
    idx = a[np.flatnonzero(y[a]==c)[0]]
    ax.imshow(train.data[idx]); ax.set_title(train.classes[c]); ax.axis('off')
plt.tight_layout(); plt.savefig(OUT / 'samples.png',dpi=180); plt.close()
x = train.data[a]
fig, ax = plt.subplots(figsize=(8,4))
for c, color in enumerate(['red','green','blue']):
    ax.plot(np.bincount(x[:,:,:,c].ravel(), minlength=256), color=color, label=color)
ax.set_xlabel('Pixel intensity'); ax.set_ylabel('Count'); ax.legend(); plt.tight_layout(); plt.savefig(OUT / 'pixel_distribution.png',dpi=180); plt.close()
stats = {'train':len(a),'val':len(b),'test':len(test_ids),'duplicates_removed':60000-len(a)-len(b)-len(test_ids),'shape':[32,32,3],'missing_pixels':0,'seed':42,'train_channel_mean':(x.mean(axis=(0,1,2))/255).tolist(),'train_channel_std':(x.std(axis=(0,1,2))/255).tolist()}
(OUT / 'statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
print(counts.to_string(index=False)); print(json.dumps(stats,indent=2)); print('EDA completed:',OUT)
