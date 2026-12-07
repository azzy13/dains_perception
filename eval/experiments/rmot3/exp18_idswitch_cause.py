"""Experiment 18: what causes the ID reassignments that survive CMC?

Each reassignment is classified by what the GT says was happening at the moment
the id changed:
  occlusion   - the object's visibility dropped below 0.2 in the gap
  offscreen   - its box left the frame
  gap         - it went undetected for >=1 frame, then came back as a new id
  contested   - another GT object overlapped it (IoU>0.3) at the switch
  clean       - none of the above: the object was plainly visible and tracked,
                and the tracker still swapped its id.  Only these are
                association failures the tracker could have avoided.
"""
import json, glob, os, sys, collections
import numpy as np
R='/isis/home/hasana3/vlmtest/GroundingDINO'
sys.path.insert(0, f'{R}/eval')
from identity_metrics import load_predictions_mot, _iou

RUN = sys.argv[1] if len(sys.argv) > 1 else f'{R}/outputs/rmot3_cmc_0900'

cause = collections.Counter(); detail = collections.defaultdict(list)
for txt in sorted(glob.glob(os.path.join(RUN, 'results', '*.txt'))):
    seq = os.path.basename(txt)[:-4]
    gtp = f'{R}/dataset/rmot3/{seq}/gt.json'
    if not os.path.isfile(gtp): continue
    gt = json.load(open(gtp)); preds = load_predictions_mot(txt)
    byfr = collections.defaultdict(list)
    for a in gt['annotations']: byfr[a['image_id']].append(a)

    tgt = {}                       # frame -> target annotation
    for f, anns in byfr.items():
        for a in anns:
            if a['role'] == 'target': tgt[f] = a

    last_id, last_f = None, None
    for f in sorted(tgt):
        a = tgt[f]
        best, bi = None, 0.5
        for p in preds.get(f, []):
            v = _iou(p['bbox_xyxy'], a['bbox_xyxy'])
            if v >= bi: best, bi = p, v
        if best is None: continue
        tid = best['track_id']
        if last_id is not None and tid != last_id:
            vis = [(tgt[g].get('visibility') or 0) for g in range(last_f, f + 1) if g in tgt]
            x1, y1, x2, y2 = a['bbox_xyxy']
            offscreen = x1 < 2 or y1 < 2 or x2 > 1918 or y2 > 1078
            contested = any(o['role'] != 'target' and _iou(o['bbox_xyxy'], a['bbox_xyxy']) > 0.3
                            for o in byfr[f])
            if vis and min(vis) < 0.2:    c = 'occlusion'
            elif offscreen:               c = 'offscreen'
            elif f - last_f > 1:          c = 'gap'
            elif contested:               c = 'contested'
            else:                         c = 'clean'
            cause[c] += 1
            detail[c].append(f"{seq} f{last_f}->{f} id{last_id}->{tid} minvis={min(vis):.2f}")
        last_id, last_f = tid, f

tot = sum(cause.values())
print(f"run: {os.path.basename(RUN)}   target-id reassignments: {tot}\n")
for c, n in cause.most_common():
    print(f"  {c:11} {n:4d}  ({n/tot*100:4.0f}%)")
print("\nexamples of 'clean' (avoidable association failures):")
for d in detail['clean'][:8]: print(f"   {d}")
print("\nexamples of 'gap':")
for d in detail['gap'][:5]: print(f"   {d}")
