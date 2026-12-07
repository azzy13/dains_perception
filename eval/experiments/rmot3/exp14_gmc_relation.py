"""Experiment 14: relation accuracy using GMC-compensated headings.

exp13 showed the GMC affine recovers the anchor's true heading far better than
raw image motion (73% vs 48% aligned).  The question that matters is whether
that is enough to make the OBJECT-CENTRIC branch of _depth_relation competitive
with the viewer-centric one (43.9% vs 97.3% today).

GT boxes throughout, so this measures the relation logic alone.
"""
import json, glob, os, math, collections, sys
import numpy as np, cv2
R='/isis/home/hasana3/vlmtest/GroundingDINO'; sys.path.insert(0, R)
from tracker.gmc import GMC

K=5; ASPECT=1080.0/1920.0; TH=0.02
WANT={'behind':'behind','in_front_of':'in-front-of'}

def ctr_px(a):
    x,y,w,h=a['bbox_xywh']; return np.array([x+w/2, y+h/2])
def ctr_n(a):
    x,y,w,h=a['bbox_xywh']; return np.array([(x+w/2)/1920.0,(y+h/2)/1080.0])
def compose(Hs):
    M=np.eye(3)
    for h in Hs: M=np.vstack([h,[0,0,1]])@M
    return M[:2,:]
def objc(dx,dy,hx,hy):
    hy_w=hy*ASPECT; s=math.hypot(hx,hy_w)
    if s==0: return None
    along=(dx*hx+(dy*ASPECT)*hy_w)/s
    if along> TH: return 'in-front-of'
    if along<-TH: return 'behind'
    return None
def viewer(dy):
    d=dy*ASPECT
    if d> TH: return 'behind'
    if d<-TH: return 'in-front-of'
    return None

agg=collections.Counter(); per=collections.defaultdict(collections.Counter)
for d in sorted(glob.glob(f'{R}/dataset/rmot3/cfg*')):
    seq=os.path.basename(d)
    gt=json.load(open(os.path.join(d,'gt.json'))); want=WANT[gt['meta']['relation']]
    byfr=collections.defaultdict(dict)
    for a in gt['annotations']:
        if a['role'] in ('target','confuser','bus'): byfr[a['image_id']][a['role']]=a
    g=GMC(downscale=2); Hs={}
    for f in range(300):
        im=cv2.imread(os.path.join(d,'images',f'{f:06d}.png'))
        if im is None: break
        Hs[f]=g.apply(im)
    for f in sorted(byfr):
        v=byfr[f]
        if not all(k in v for k in ('bus','target','confuser')): continue
        if any((v[k].get('visibility') or 0)<0.2 for k in ('bus','target','confuser')): continue
        if f-K not in byfr or 'bus' not in byfr[f-K]: continue
        if any(x not in Hs for x in range(f-K+1,f+1)): continue
        M=compose([Hs[x] for x in range(f-K+1,f+1)])
        now=ctr_px(v['bus']); old=ctr_px(byfr[f-K]['bus'])
        vec_raw=now-old
        vec_gmc=now-(M[:2,:2]@old+M[:2,2])
        def unit(vec):
            n=np.linalg.norm(vec)
            if n<1e-6: return None
            # to normalised image coords (x/W, y/H) before use
            u=np.array([vec[0]/1920.0, vec[1]/1080.0]); m=np.linalg.norm(u)
            return u/m if m>1e-9 else None
        bus_n=ctr_n(v['bus'])
        for role in ('target','confuser'):
            n1=ctr_n(v[role]); dx,dy=n1[0]-bus_n[0], n1[1]-bus_n[1]
            truth = want if role=='target' else ('behind' if want=='in-front-of' else 'in-front-of')
            for tag,vec in (('raw',vec_raw),('gmc',vec_gmc)):
                u=unit(vec)
                got = objc(dx,dy,u[0],u[1]) if u is not None else None
                k='ok' if got==truth else ('none' if got is None else 'WRONG')
                agg[f'{tag}_{k}']+=1; per[seq][f'{tag}_{k}']+=1
            k='ok' if viewer(dy)==truth else ('none' if viewer(dy) is None else 'WRONG')
            agg[f'view_{k}']+=1; per[seq][f'view_{k}']+=1

tot=sum(agg[f'raw_{k}'] for k in ('ok','WRONG','none'))
print(f"pairs={tot}\n")
print(f"{'method':34} {'correct':>8} {'wrong':>7} {'abstain':>8}")
for tag,label in (('raw','object-centric, raw heading'),
                  ('gmc','object-centric, GMC-compensated'),
                  ('view','viewer-centric (current default)')):
    o,w,n=agg[f'{tag}_ok'],agg[f'{tag}_WRONG'],agg[f'{tag}_none']
    print(f"{label:34} {o/tot*100:7.1f}% {w/tot*100:6.1f}% {n/tot*100:7.1f}%")
print(f"\nper-sequence (object-centric GMC vs viewer):")
for s in sorted(per):
    p=per[s]; t=sum(p[f'gmc_{k}'] for k in ('ok','WRONG','none')) or 1
    tv=sum(p[f'view_{k}'] for k in ('ok','WRONG','none')) or 1
    print(f"  {s:16} gmc={p['gmc_ok']/t*100:5.1f}%   viewer={p['view_ok']/tv*100:5.1f}%")
