"""Exploratory image evaluation. Duplicate clusters are NOT patient IDs."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.metrics import pairwise_distances

expected = json.loads(Path('results/data-audit.json').read_text())['archives']
for source, checksum in expected.items():
    with Path('kaggle-'+source+'.zip').open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != checksum:
        raise ValueError(f'{source}: archive differs from recorded dataset version')

out=Path('kaggle-clean');out.mkdir(exist_ok=False)
rows=[]
for source in ['masoud','sartaj']:
 with zipfile.ZipFile('kaggle-'+source+'.zip') as z:
  for name in sorted(z.namelist()):
   if not name.lower().endswith(('.jpg','.jpeg','.png')):continue
   label=Path(name).parent.name.replace('no_tumor','notumor').replace('_tumor','')
   if label not in ['glioma','meningioma','pituitary','notumor']:raise ValueError(label)
   raw=z.read(name)
   with Image.open(io.BytesIO(raw)) as im:
    gray=im.convert('L');a=np.asarray(gray.resize((48,48),Image.Resampling.BILINEAR)).astype(float)
    if np.ptp(a)==0:continue
    a=np.round(255*(a-a.min())/np.ptp(a)).astype('uint8')
    ph=dctn(np.asarray(gray.resize((32,32)),dtype=float),norm='ortho')[:8,:8].ravel()[1:]
   rows.append(dict(source=source,name=name,label=label,digest=hashlib.sha256(a.tobytes()).hexdigest(),ph=ph>np.median(ph),image=a))
n=len(rows);parent=list(range(n))
def root(i):
 while parent[i]!=i:
  parent[i]=parent[parent[i]];i=parent[i]
 return i
def union(a,b):
 a,b=root(a),root(b)
 if a!=b:parent[b]=a
seen={}
for i,r in enumerate(rows):
 if r['digest'] in seen:union(i,seen[r['digest']])
 seen[r['digest']]=i
bits=np.stack([r['ph'] for r in rows]);near_edges=0
for start in range(0,n,200):
 distances=pairwise_distances(bits[start:start+200],bits,metric='hamming',n_jobs=2)
 for local,j in np.argwhere(distances<=4/63+1e-9):
  i=start+local
  if j<i:union(i,int(j));near_edges+=1
clusters={}
for i in range(n):clusters.setdefault(root(i),[]).append(i)
conflicts={k for k,v in clusters.items() if len({rows[i]['label'] for i in v})>1}
kept=[];exact_seen=set()
for i,r in enumerate(rows):
 if root(i) in conflicts or r['digest'] in exact_seen:continue
 exact_seen.add(r['digest']);kept.append(i)
with (out/'manifest.csv').open('w',newline='') as stream:
 w=csv.writer(stream);w.writerow(['path','cluster_id','label'])
 for i in kept:
  r=rows[i];filename=f'{i}.png';Image.fromarray(r['image']).save(out/filename)
  w.writerow([filename,f'dup-{root(i)}',r['label']])
audit=dict(raw_images=n,raw_counts=dict(Counter((r['source']+'/'+r['label']) for r in rows)),unique_model_inputs=len(seen),near_pair_edges=near_edges,conflicting_clusters=len(conflicts),quarantined_images=sum(len(clusters[k]) for k in conflicts),kept_images=len(kept),kept_clusters=len(set(root(i) for i in kept)),kept_counts=dict(Counter(rows[i]['label'] for i in kept)),cross_source_clusters=sum(len({rows[i]['source'] for i in v})>1 for v in clusters.values()),archives={s:hashlib.sha256(Path('kaggle-'+s+'.zip').read_bytes()).hexdigest() for s in ['masoud','sartaj']})
(out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit))
