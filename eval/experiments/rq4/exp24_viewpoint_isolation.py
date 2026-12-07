"""Experiment 24 (RQ4): relation accuracy per viewpoint bin, GT boxes.

The isolation protocol of Sec. 4.4 (Table 4.11) on the RQ4 sequences
(dataset/rq4/<viewpoint>/), one row per formulation:

  3-D world yaw        GT positions + GT bus yaw (upper bound)
  viewer-centric       deployed rule: vertical image offset, aspect-corrected
  object-centric       image-space heading of the bus box over 5 frames (raw)
  ground plane + pose  GT camera pose -> centre@half-height on the road,
                       bus heading from a 1 s constant-velocity fit of its
                       projected track, last confident heading held when slow

Run from repo root:
  python eval/experiments/rq4/exp24_viewpoint_isolation.py [root ...]
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ground_plane import Camera, ground_point  # noqa: E402
from exp23_ground_heading import cv_heading, rel_vec  # noqa: E402

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WANT = {"behind": "behind", "in_front_of": "in-front-of"}
TH_IMG = 0.02


def viewer(dy, aspect):
    d = dy * aspect
    return "in-front-of" if d < -TH_IMG else ("behind" if d > TH_IMG else None)


def objc(dx, dy, hx, hy, aspect):
    hy_w = hy * aspect
    s = math.hypot(hx, hy_w)
    if s == 0:
        return None
    along = (dx * hx + (dy * aspect) * hy_w) / s
    return "in-front-of" if along > TH_IMG else ("behind" if along < -TH_IMG else None)


def score_dir(seq_dirs):
    acc = collections.Counter()
    n = 0
    for seqdir in seq_dirs:
        gt = json.load(open(os.path.join(seqdir, "gt.json")))
        want = WANT[gt["meta"]["relation"]]
        ims = {im["id"]: im for im in gt["images"]}
        W, H = gt["images"][0]["width"], gt["images"][0]["height"]
        aspect = H / W
        cams = {i: Camera(im["camera"], W, H) for i, im in ims.items()}
        byfr = collections.defaultdict(dict)
        for a in gt["annotations"]:
            if a["role"] in ("bus", "target", "confuser") and not a.get("truncated") \
                    and (a.get("visibility") or 0) >= 0.2:
                byfr[a["image_id"]][a["role"]] = a
        C = {f: ((d["bus"]["bbox_xywh"][0] + d["bus"]["bbox_xywh"][2] / 2) / W,
                 (d["bus"]["bbox_xywh"][1] + d["bus"]["bbox_xywh"][3] / 2) / H)
             for f, d in byfr.items() if "bus" in d}
        bus_track = {f: ground_point(cams[f], d["bus"]["bbox_xywh"], "bus", "centre_h2")
                     for f, d in byfr.items() if "bus" in d}
        bus_track = {f: p for f, p in bus_track.items() if p is not None}
        last = None
        for f in sorted(byfr):
            d = byfr[f]
            h = cv_heading(bus_track, f, 10, 1.0) if f in bus_track else None
            if h is not None:
                last = h
            else:
                h = last
            if not all(k in d for k in ("bus", "target", "confuser")):
                continue
            if not ims[f].get("unambiguous", True):
                continue  # the scene no longer matches the prompt (slot lost)
            hv = (0.0, 0.0)
            if f - 5 in C:
                v = (C[f][0] - C[f - 5][0], C[f][1] - C[f - 5][1])
                m = math.hypot(*v)
                if m > 1e-6:
                    hv = (v[0] / m, v[1] / m)
            bx, by = C[f]
            byaw = math.radians(d["bus"]["world_position"]["yaw"])
            hgt = (math.cos(byaw), math.sin(byaw))
            bw = d["bus"]["world_position"]
            for role in ("target", "confuser"):
                truth = want if role == "target" else ("behind" if want == "in-front-of" else "in-front-of")
                n += 1
                a = d[role]
                x, y, w, hh = a["bbox_xywh"]
                dx, dy = (x + w / 2) / W - bx, (y + hh / 2) / H - by
                tw = a["world_position"]
                pt = ground_point(cams[f], a["bbox_xywh"], "car", "centre_h2")
                pb = bus_track.get(f)
                got = {
                    "world": rel_vec((tw["x"], tw["y"]), (bw["x"], bw["y"]), hgt),
                    "viewer": viewer(dy, aspect),
                    "objc": objc(dx, dy, *hv, aspect),
                    "ground": None if (h is None or pt is None or pb is None) else rel_vec(pt, pb, h),
                }
                for k, g in got.items():
                    acc[(k, "ok" if g == truth else ("none" if g is None else "wrong"))] += 1
    return acc, n


LABELS = (("world", "3-D world yaw (bound)"), ("viewer", "viewer-centric (deployed)"),
          ("objc", "object-centric, raw image motion"), ("ground", "ground plane + pose (RQ4)"))


def main(roots):
    for root in roots:
        for vp in ("following", "oncoming", "side"):
            dirs = sorted(d for d in glob.glob(os.path.join(root, vp, "cfg*"))
                          if os.path.exists(os.path.join(d, "gt.json")))
            if not dirs:
                continue
            acc, n = score_dir(dirs)
            print(f"\n{root}/{vp}: {len(dirs)} seqs, {n} target/confuser pairs")
            for k, label in LABELS:
                print(f"   {label:36s} correct {acc[(k, 'ok')] / n * 100:5.1f}%  wrong "
                      f"{acc[(k, 'wrong')] / n * 100:5.1f}%  abstain {acc[(k, 'none')] / n * 100:5.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(R, "dataset", "rq4")])
