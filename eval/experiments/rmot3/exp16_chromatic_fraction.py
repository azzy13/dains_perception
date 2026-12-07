"""Experiment 16: separate chromatic from achromatic objects by the FRACTION of
pixels that are chromatic, rather than by the chroma of the most colourful ones.

exp15 showed the top-percentile statistic makes a black car look chromatic (its
highlights clear CHROMA_MIN), which costs more on Refer-KITTI's black/silver
vocabulary than it gains on red.  A red car should have a substantial share of
genuinely chromatic pixels; a black one should have almost none.
"""
import json, glob, os, sys, collections
import numpy as np, cv2
R='/isis/home/hasana3/vlmtest/GroundingDINO'; sys.path.insert(0,f'{R}/eval')
import color_classifier as cc

def frac_chromatic(crop_rgb, thr):
    lab=cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).reshape(-1,3).astype(np.float32)
    ch=np.hypot(lab[:,1]-128.0, lab[:,2]-128.0)
    return float((ch>=thr).mean())

def load_boxes(seq):
    out=collections.defaultdict(dict)
    p=f'{R}/dataset/referkitti/KITTI/training/label_02/{seq}.txt'
    if not os.path.isfile(p): return out
    for line in open(p):
        f=line.split()
        if len(f)<10 or f[2]=='DontCare': continue
        if int(f[1])<0: continue
        out[int(f[0])][int(f[1])]=[float(f[6]),float(f[7]),float(f[8]),float(f[9])]
    return out

KEY=('black','silver','light','red')
samples=collections.defaultdict(list)
for expr in sorted(glob.glob(f'{R}/dataset/referkitti/expression/*/*.json')):
    name=os.path.basename(expr).lower()
    colour=next((k for k in KEY if k in name), None)
    if colour is None: continue
    seq=os.path.basename(os.path.dirname(expr))
    boxes=load_boxes(seq)
    if not boxes: continue
    imdir=f'{R}/dataset/referkitti/KITTI/training/image_02/{seq}'
    for fr_s, ids in sorted(json.load(open(expr)).get('label',{}).items(),
                            key=lambda kv:int(kv[0]))[::20][:6]:
        fr=int(fr_s); img=cv2.imread(os.path.join(imdir,f'{fr:06d}.png'))
        if img is None: continue
        for tid in (ids if isinstance(ids,list) else [ids]):
            bb=boxes.get(fr,{}).get(int(tid))
            if bb is None: continue
            x1,y1,x2,y2=[int(v) for v in bb]
            c=img[max(0,y1):y2, max(0,x1):x2]
            if c.size==0 or min(c.shape[:2])<10: continue
            samples[colour].append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))

# rmot3 red sedans, as the positive control
for d in sorted(glob.glob(f'{R}/dataset/rmot3/cfg*'))[:4]:
    gt=json.load(open(os.path.join(d,'gt.json')))
    byfr=collections.defaultdict(list)
    for a in gt['annotations']: byfr[a['image_id']].append(a)
    for fr in range(0,300,40):
        img=cv2.imread(os.path.join(d,'images',f'{fr:06d}.png'))
        if img is None: continue
        for a in byfr.get(fr,[]):
            if a['role'] not in ('target','bus'): continue
            if (a.get('visibility') or 0)<0.4: continue
            x1,y1,x2,y2=[int(v) for v in a['bbox_xyxy']]
            c=img[max(0,y1):y2, max(0,x1):x2]
            if c.size==0 or min(c.shape[:2])<10: continue
            samples[f"rmot3_{'red' if a['role']=='target' else 'white'}"].append(
                cv2.cvtColor(c, cv2.COLOR_BGR2RGB))

print(f"fraction of pixels with chroma >= threshold (median over objects)\n")
print(f"{'class':16} {'n':>5}" + "".join(f"{'thr'+str(t):>9}" for t in (12,18,25)))
for k in sorted(samples):
    v=samples[k]
    row=f"{k:16} {len(v):5d}"
    for t in (12,18,25):
        row+=f"{np.median([frac_chromatic(c,t) for c in v])*100:8.1f}%"
    print(row)
