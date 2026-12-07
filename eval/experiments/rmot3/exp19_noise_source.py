"""Experiment 19: with fuse_score off, recall is high but precision halves.
What exactly are the extra emissions?  Classified against GT role, plus the
detection confidence and box size of each, so the right gate can be chosen
rather than guessed."""
import json, glob, os, sys, collections
import numpy as np
R='/isis/home/hasana3/vlmtest/GroundingDINO'; sys.path.insert(0,f'{R}/eval')
from identity_metrics import load_predictions_mot, _iou

CLEAN=[s for s in sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{R}/dataset/rmot3/*/gt.json'))
       if (json.load(open(f'{R}/dataset/rmot3/{s}/gt.json'))['meta'].get('unambiguous_frac') or 0)>=0.9]
RUN=sys.argv[1]

def mot_rows(path):
    out=collections.defaultdict(list)
    for line in open(path):
        p=line.strip().split(',')
        if len(p)<7: continue
        fr,tid=int(p[0])-1,int(p[1]); x,y,w,h=map(float,p[2:6])
        try: sc=float(p[6])
        except Exception: sc=-1.0
        out[fr].append({'track_id':tid,'bbox_xyxy':[x,y,x+w,y+h],'score':sc,'area':w*h})
    return out

hit=collections.Counter(); scores=collections.defaultdict(list); areas=collections.defaultdict(list)
for seq in CLEAN:
    txt=os.path.join(RUN,'results',f'{seq}.txt')
    if not os.path.isfile(txt): continue
    gt=json.load(open(f'{R}/dataset/rmot3/{seq}/gt.json'))
    byfr=collections.defaultdict(list)
    for a in gt['annotations']: byfr[a['image_id']].append(a)
    for fr,preds in mot_rows(txt).items():
        for p in preds:
            best,bi=None,0.5
            for a in byfr.get(fr,[]):
                v=_iou(p['bbox_xyxy'],a['bbox_xyxy'])
                if v>=bi: best,bi=a,v
            lab = best['role'] if best else 'NO_GT_MATCH'
            hit[lab]+=1; scores[lab].append(p['score']); areas[lab].append(p['area'])

tot=sum(hit.values())
print(f"run: {os.path.basename(RUN)}   emissions on clean sequences: {tot}\n")
print(f"{'matched':14} {'n':>6} {'share':>7} {'med score':>10} {'med area':>10}")
for k,n in hit.most_common():
    s=[x for x in scores[k] if x>=0]
    print(f"{k:14} {n:6d} {n/tot*100:6.1f}% "
          f"{np.median(s) if s else float('nan'):10.3f} {np.median(areas[k]):10.0f}")
# how much would a score gate cost/save?
print("\nif we dropped emissions below a score floor:")
for thr in (0.15,0.20,0.25,0.30,0.40):
    keep=collections.Counter()
    for k in hit:
        s=np.array([x for x in scores[k] if x>=0])
        keep[k]=int((s>=thr).sum()) if s.size else 0
    t=sum(keep.values()) or 1
    good=keep['target']
    print(f"  score>={thr:.2f}: kept={t:5d}  target={good:5d} ({good/t*100:4.1f}% of kept)  "
          f"confuser={keep['confuser']:4d}  no-match={keep['NO_GT_MATCH']:4d}")
