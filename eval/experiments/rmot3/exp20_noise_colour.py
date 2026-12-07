"""Experiment 20: can colour reject the noise that fuse_score used to suppress?

exp19 showed the extra emissions are spurious boxes and unrelated traffic (62%
combined), not the confuser (1.2%).  The colour classifier now reaches 98% on
red, so if that noise is largely non-red the scorer's colour term can reject it
without touching the small front targets an area gate would kill.
"""
import json, glob, os, sys, collections
import numpy as np
R='/isis/home/hasana3/vlmtest/GroundingDINO'; sys.path.insert(0,f'{R}/eval')
from identity_metrics import _iou
RUN=sys.argv[1]
CLEAN=[s for s in sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{R}/dataset/rmot3/*/gt.json'))
       if (json.load(open(f'{R}/dataset/rmot3/{s}/gt.json'))['meta'].get('unambiguous_frac') or 0)>=0.9]

role_colour=collections.defaultdict(collections.Counter)
role_area=collections.defaultdict(list)
for seq in CLEAN:
    sg=os.path.join(RUN,'results',f'{seq}_scene_graphs.jsonl')
    if not os.path.isfile(sg): continue
    gt=json.load(open(f'{R}/dataset/rmot3/{seq}/gt.json'))
    byfr=collections.defaultdict(list)
    for a in gt['annotations']: byfr[a['image_id']].append(a)
    for line in open(sg):
        r=json.loads(line); fr=r['frame_id']
        for n in r.get('nodes',[]):
            if n.get('role')!='target_candidate': continue
            x,y,w,h=n['bbox_tlwh']; box=[x,y,x+w,y+h]
            best,bi=None,0.5
            for a in byfr.get(fr,[]):
                v=_iou(box,a['bbox_xyxy'])
                if v>=bi: best,bi=a,v
            lab=best['role'] if best else 'NO_GT_MATCH'
            role_colour[lab][n.get('color')]+=1
            role_area[lab].append(w*h)

print(f"run: {os.path.basename(RUN)}   target_candidate nodes on clean seqs\n")
print(f"{'matched':14} {'n':>6} {'% red':>7} {'p10 area':>9} {'p50 area':>9}  top colours")
for lab in ('target','confuser','distractor','NO_GT_MATCH','bus'):
    c=role_colour[lab]; n=sum(c.values())
    if not n: continue
    a=np.array(role_area[lab])
    top=', '.join(f"{k}:{v}" for k,v in c.most_common(3))
    print(f"{lab:14} {n:6d} {c.get('red',0)/n*100:6.1f}% {np.percentile(a,10):9.0f} "
          f"{np.percentile(a,50):9.0f}  {top}")

print("\nif non-red target candidates were rejected:")
kept={lab:role_colour[lab].get('red',0) for lab in role_colour}
tot=sum(kept.values()) or 1
print(f"  kept={tot}  target={kept.get('target',0)} ({kept.get('target',0)/tot*100:.1f}% of kept)  "
      f"distractor={kept.get('distractor',0)}  no-match={kept.get('NO_GT_MATCH',0)}  "
      f"confuser={kept.get('confuser',0)}")
