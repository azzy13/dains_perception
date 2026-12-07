"""Experiment 22 (RQ4 week 1): can the camera pose put a box on the road?

GT boxes + GT camera pose from rmot3, compared with each vehicle's GT world
position (its ground point; rmot3 roads are flat to +-3 cm).

  1. Sanity: project world positions into the image; they must land in/under
     their boxes, or the camera model is wrong.
  2. Ground error per reference point (bottom / centre / centre at half
     height), overall and split into the component along the bus's heading
     (which is what decides behind / in front) and across it.
  3. Relation accuracy on target/confuser pairs when the positions come from
     the projection but the heading is still GT yaw -- isolates the projector.

Run from repo root:  python eval/experiments/rq4/exp22_projector.py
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

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WANT = {"behind": "behind", "in_front_of": "in-front-of"}
METHODS = ("bottom", "centre", "centre_h2")
TH = 0.5  # metres, as exp8's world_rel


def rel(t_xy, b_xy, yaw_deg):
    hx, hy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    d = (t_xy[0] - b_xy[0]) * hx + (t_xy[1] - b_xy[1]) * hy
    return "in-front-of" if d > TH else ("behind" if d < -TH else None)


def main():
    px_err, inside = [], 0
    err = {m: collections.defaultdict(list) for m in METHODS}  # m -> cls -> [(along, across)]
    acc = collections.Counter()
    npairs = 0
    for seqdir in sorted(glob.glob(f"{R}/dataset/rmot3/cfg*")):
        gt = json.load(open(os.path.join(seqdir, "gt.json")))
        want = WANT[gt["meta"]["relation"]]
        cams = {im["id"]: Camera(im["camera"], im["width"], im["height"]) for im in gt["images"]}
        byfr = collections.defaultdict(dict)
        for a in gt["annotations"]:
            if a.get("truncated") or (a.get("visibility") or 0) < 0.2:
                continue
            byfr[a["image_id"]][a["gt_id"]] = a
            # 1. forward projection sanity
            cam = cams[a["image_id"]]
            wp = a["world_position"]
            uv = cam.world_to_pixel(np.array([wp["x"], wp["y"], wp["z"]]))
            x, y, w, h = a["bbox_xywh"]
            if uv is not None:
                px_err.append(math.hypot(uv[0] - (x + w / 2), uv[1] - (y + h)))
                inside += (x <= uv[0] <= x + w) and (y <= uv[1] <= y + h * 1.05)
        for f, objs in byfr.items():
            cam = cams[f]
            bus = next((a for a in objs.values() if a["role"] == "bus"), None)
            yaw = bus["world_position"]["yaw"] if bus else None
            for a in objs.values():
                wp = a["world_position"]
                for m in METHODS:
                    p = ground_point(cam, a["bbox_xywh"], a["class"], m)
                    if p is None:
                        continue
                    dx, dy = p[0] - wp["x"], p[1] - wp["y"]
                    if yaw is not None:
                        hx, hy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                        err[m][a["class"]].append((dx * hx + dy * hy, -dx * hy + dy * hx))
            # 3. relation with projected positions, GT yaw
            roles = {a["role"]: a for a in objs.values()}
            if not all(k in roles for k in ("bus", "target", "confuser")):
                continue
            for role in ("target", "confuser"):
                truth = want if role == "target" else ("behind" if want == "in-front-of" else "in-front-of")
                npairs += 1
                t, b = roles[role], roles["bus"]
                gt_rel = rel((t["world_position"]["x"], t["world_position"]["y"]),
                             (b["world_position"]["x"], b["world_position"]["y"]), yaw)
                acc[("gt3d", gt_rel == truth, gt_rel is None)] += 1
                for m in METHODS:
                    pt = ground_point(cam, t["bbox_xywh"], t["class"], m)
                    pb = ground_point(cam, b["bbox_xywh"], b["class"], m)
                    got = None if pt is None or pb is None else rel(pt, pb, yaw)
                    acc[(m, got == truth, got is None)] += 1

    pe = np.array(px_err)
    print(f"1. world->pixel: {len(pe)} boxes, ground point inside its box {inside / len(pe) * 100:.1f}%, "
          f"distance to bottom-centre median {np.median(pe):.1f}px p90 {np.percentile(pe, 90):.1f}px\n")
    print("2. ground-position error (m), along / across the bus heading, |median| and p90 of |err|")
    for m in METHODS:
        for cls in ("car", "bus"):
            e = np.array(err[m][cls])
            if not len(e):
                continue
            print(f"   {m:10s} {cls:4s} n={len(e):6d}  along med {np.median(e[:, 0]):+6.2f} "
                  f"p90|.| {np.percentile(abs(e[:, 0]), 90):5.2f}   across med {np.median(e[:, 1]):+6.2f} "
                  f"p90|.| {np.percentile(abs(e[:, 1]), 90):5.2f}")
    print(f"\n3. relation on {npairs} target/confuser pairs, heading = GT bus yaw")
    for m in ("gt3d",) + METHODS:
        ok = acc[(m, True, False)]
        none = acc[(m, False, True)]
        wrong = npairs - ok - none
        print(f"   {m:10s} correct {ok / npairs * 100:5.1f}%  wrong {wrong / npairs * 100:5.1f}%  "
              f"abstain {none / npairs * 100:5.1f}%")


if __name__ == "__main__":
    main()
