"""Experiment 15: does the chroma-measurement fix carry to Refer-KITTI?

color_classifier.py's own notes record that on Refer-KITTI **0.0%** of crops
inside red-annotated boxes reached CHROMA_MIN, and the chromatic branch was
gated to abstain because of it.  exp6 showed the cause is measuring chroma over
a whole detection box, which is mostly background -- not a property of
Refer-KITTI.  If that diagnosis is right, the fix should move this number on
real footage too.

Colour ground truth comes from the expressions themselves: `black-cars.json`
lists the object ids that are black in each frame, `cars-in-silver.json` the
silver ones, and so on.
"""
import json, glob, os, sys, collections
import numpy as np, cv2
R='/isis/home/hasana3/vlmtest/GroundingDINO'; sys.path.insert(0, f'{R}/eval')
import color_classifier as cc

KEY = {'black': 'black', 'silver': 'silver', 'light': 'light', 'red': 'red'}

def load_boxes(seq):
    """frame -> {track_id: [x1,y1,x2,y2]} from KITTI label_02."""
    out = collections.defaultdict(dict)
    p = f'{R}/dataset/referkitti/KITTI/training/label_02/{seq}.txt'
    if not os.path.isfile(p): return out
    for line in open(p):
        f = line.split()
        if len(f) < 10: continue
        if f[2] in ('DontCare',): continue
        fr, tid = int(f[0]), int(f[1])
        if tid < 0: continue
        out[fr][tid] = [float(f[6]), float(f[7]), float(f[8]), float(f[9])]
    return out

def colour_of_expression(name):
    n = name.lower()
    for k in KEY:
        if k in n: return KEY[k]
    return None

def measure(whole_crop_chroma: bool):
    """Return {colour: (n, frac_reaching_CHROMA_MIN, frac_labelled_correctly)}"""
    orig = cc.lab_stats
    if whole_crop_chroma:
        def legacy(crop_rgb):
            lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).reshape(-1,3).astype(np.float32)
            med = np.median(lab, axis=0)
            a, b = float(med[1])-128.0, float(med[2])-128.0
            return float(med[0])*100.0/255.0, float(np.hypot(a,b)), \
                   float(np.degrees(np.arctan2(b,a))%360.0)
        cc.lab_stats = legacy
    try:
        stat = collections.defaultdict(lambda: [0,0,0])
        for expr_path in sorted(glob.glob(f'{R}/dataset/referkitti/expression/*/*.json')):
            colour = colour_of_expression(os.path.basename(expr_path))
            if colour is None: continue
            seq = os.path.basename(os.path.dirname(expr_path))
            d = json.load(open(expr_path))
            boxes = load_boxes(seq)
            if not boxes: continue
            imdir = f'{R}/dataset/referkitti/KITTI/training/image_02/{seq}'
            frames = sorted(d.get('label', {}).items(), key=lambda kv: int(kv[0]))[::20]
            for fr_s, ids in frames[:6]:
                fr = int(fr_s)
                img = cv2.imread(os.path.join(imdir, f'{fr:06d}.png'))
                if img is None: continue
                for tid in (ids if isinstance(ids, list) else [ids]):
                    bb = boxes.get(fr, {}).get(int(tid))
                    if bb is None: continue
                    x1,y1,x2,y2 = [int(v) for v in bb]
                    crop = img[max(0,y1):y2, max(0,x1):x2]
                    if crop.size == 0 or min(crop.shape[:2]) < 10: continue
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    L, ch, hue = cc.lab_stats(rgb)
                    lbl = cc.patch_votes(rgb)[0]
                    s = stat[colour]
                    s[0] += 1
                    s[1] += int(ch >= cc.CHROMA_MIN)
                    s[2] += int(cc._labels_match(lbl, colour) if hasattr(cc,'_labels_match') else lbl==colour)
        return {k: (v[0], v[1]/v[0] if v[0] else 0, v[2]/v[0] if v[0] else 0)
                for k, v in stat.items()}
    finally:
        cc.lab_stats = orig

for tag, legacy in (("BEFORE (whole-crop median chroma)", True),
                    ("AFTER  (chroma from the object's pixels)", False)):
    res = measure(legacy)
    print(f"\n=== {tag} ===")
    print(f"  {'colour':9} {'n':>5} {'>=CHROMA_MIN':>13} {'label correct':>14}")
    for c in sorted(res):
        n, fc, fl = res[c]
        print(f"  {c:9} {n:5d} {fc*100:12.1f}% {fl*100:13.1f}%")
