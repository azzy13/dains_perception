# rmot3 — bugs found, what each changed

`dataset/rmot3`: 11 seqs × 300 frames, CARLA drone cam. 7× "red sedan behind the
bus", 4× "in front of". Matched confuser on the opposite side, so only the
relation can answer. Measured 2026-09-10. Scripts: `eval/experiments/rmot3/`.

## Change → effect

| # | change | file | effect |
|---|---|---|---|
| 1 | relation sign inverted | `scene_graph.py` `_depth_relation` | **1.5% → 97.3%** correct (GT boxes) |
| 2 | `text_threshold` 0.80→0.40 | CLI only | empty phrases **77% → 0%**; cfg03 anchors **16→269**/300 |
| 3 | colour sampled over background | `scene_graph.py` `_dominant_color_from_crop` | red **15.4% → 97.9%**, bus-as-red 0.0% |
| 4 | ~~same bug in chroma gate~~ | ~~`color_classifier.py` `lab_stats`~~ | **REVERTED** — helped red but regressed black 82.8%→43.8% on Refer-KITTI; unused by rmot3 (referring filter is off under `--grounded`). See the colour section. |
| 5 | tensor on wrong GPU | `worker_clean.py:965` +2 | GPU-1 silently returned **zero detections** |
| 6 | no `set_device()` per thread | `eval_carla.py` | `ms_deform_attn` on wrong device → device-side assert |
| 7 | `sys.path.pop(0)` race | `groundingdino/util/slconfig.py` | killed a GPU thread at load; now 48 concurrent loads, 0 errors |
| 8 | viz not disableable | `eval_carla.py` | added `--no-visualize_scene_graph` (~6 min/seq vs <1 min GPU) |
| 9 | relation preferred the worse branch | `scene_graph.py` `PREFER_VIEWER_DEPTH` | object-centric 44%/66% → viewer-centric **97.3%** |
| 10 | tracker blind to camera motion | `tracker/gmc.py` + `byte_tracker.py` | ID reassignments **91 → 26**; SP +0.072, DCR −0.125 |
| 11 | SID measured the wrong thing | `eval/identity_metrics.py` (new) | old SID reported 8 where 83 ids were actually reassigned |
| 12 | anchors invisible in output | `worker_clean.py` | blue `anchor` box, no id (they are never emitted) |
| 13 | scene graphs unreadable (JSONL) | `eval/scene_graph_video.py` (new) | graphviz beside the tracking view, as MP4 |
| 14 | `fuse_score` barred low-confidence detections from associating at all | `--tracker_kv mot20=true` | front SR **0.199 → 0.685**; SP 0.647 → 0.466 |
| 15 | colour never consulted when scoring candidates | `query_grounding.py` `attributes_hold` (new) | keeps 100% of targets, drops 85% of distractors / 100% of buses |
| 16 | 5 of 11 sequences ambiguous by their own GT | evaluation protocol | scores now reported on the 6 `unambiguous_frac == 1.0` sequences |

Originals of all edited files backed up. Nothing deleted.

## The main finding — relation answered backwards

GT boxes only, no detector/tracker/colour. 4,588 pairs.

| method | correct | wrong |
|---|---:|---:|
| GT 3D world-yaw (upper bound) | **99.2%** | 0.8% |
| viewer-centric, as written | **1.5%** | **97.3%** |
| viewer-centric, sign fixed | **97.3%** | 1.5% |
| object-centric, real GT heading | **43.9%** | 33.9% |

- Dataset is sound (99.2% bound).
- "In front of" = ahead along travel = **further** from a following camera, not
  nearer. Holds for drone + forward-facing car cams; reverses for oncoming views.
- **Object-centric is at chance, and the code prefers it when a heading exists** —
  picks 44% over 97%. This is the research problem, not a bug.

## Why `front` collapsed (baseline, 11/11)

| group | SP | SR | DCR |
|---|---:|---:|---:|
| behind (7) | 0.42–0.83 | 0.29–0.93 | 0.17–0.53 |
| front (4) | **0.000–0.086** | 0.000–0.153 | **0.86–0.996** |

DCR 0.994 = nearly every box was the confuser. ~100% wrong = inversion; chance = 50%.

## Heading recovery fails under a moving camera (drone)

Reference "ahead" direction from GT (in a `behind` clip the confuser leads and
the target trails). Compared against what a tracker actually recovers — the
anchor's image-space displacement (`exp9`, `exp10`).

| anchor heading estimate | aligned <60° | opposed >120° | median angle |
|---|---:|---:|---:|
| raw image motion | 48% | **36%** | 69° |
| ego-compensated, frame-median displacement (`exp10`) | 63% | 28% | 29° |
| **ego-compensated, GMC affine** (`exp13`) | **73%** | **16%** | **12°** |

Image displacement = object motion **+** camera motion. With a flying drone the
camera term dominates, so the recovered heading is near-random — cfg10_behind is
62% *opposed* (median 136°).

The GMC affine (`tracker/gmc.py`) is a far better ego-motion estimate than a
median displacement, and it largely fixes the heading: median error 69° → 12°.

### But a good heading is not enough (`exp14`)

Relation accuracy on GT boxes, 4,488 pairs:

| relation branch | correct | wrong | abstain |
|---|---:|---:|---:|
| object-centric, raw heading | 44.8% | 34.7% | 20.5% |
| object-centric, **GMC-compensated** | **66.3%** | 16.3% | 17.4% |
| viewer-centric (current default) | **97.3%** | 1.5% | 1.2% |

GMC lifts the object-centric branch by +21.5 points but it still loses badly, and
beats viewer-centric on exactly one sequence of eleven (cfg08, 63.3% vs 50.0%).

**This is the sharper result.** The heading is now good — 12° median error — and
the relation is still only 66% correct. The limitation is therefore *not*
ego-motion estimation, which is solved here: it is that projecting a 3-D
road-frame relation through a 2-D image-space heading is ambiguous under
perspective, because "ahead along the road" maps to different image directions
depending on depth.

**Consequence:** `_depth_relation` preferred the heading branch whenever a
heading existed, so fixing anchor detection *increased* how often the worse
estimator ran. `PREFER_VIEWER_DEPTH = True` now prefers image depth-order; set
False for a static camera, or where a metric heading is available (stereo, IMU,
known camera pose) rather than one recovered from image motion.

**For the paper:** object-centric spatial relations are not recoverable from
monocular image-space tracking, and this holds *after* ego-motion is properly
compensated — so it is a limit of the image-space formulation, not of the motion
estimate. A viewer-centric depth heuristic reaches 97.3% when the camera holds a
consistent along-track viewpoint, but carries that viewpoint as an assumption.

## Colour — LAB was not the problem

Only 11–20% of a target box is car (vis 0.37–0.55); red pixels exist (chroma 50)
but average to gray. Same bug in 3 places.

**Do not swap in segmentation + a colour model:** GrabCut scored 11/27 vs 26/27
for a chroma threshold, and failed on 8/53 crops. `color_classifier.py` already
has the transfer-safe design; it was fed a broken measurement. `CHROMA_MIN=18`
needs no retuning (separates 99.3% from 5.3%).

**Refer-KITTI — prediction TESTED, and half wrong (`exp15`, `exp16`).** The fix
was applied to `color_classifier.lab_stats` and measured on real footage, using
the expressions themselves as colour GT (`black-cars.json` etc.):

| colour | ≥CHROMA_MIN before → after | label correct before → after |
|---|---|---|
| red | 0.0% → **100%** | 17.6% → **52.9%** |
| black | 0.0% → 67.2% | **82.8% → 43.8%** |
| light | 0.0% → 57.3% | **11.0% → 3.7%** |

The chromatic half improved as predicted. The achromatic half **regressed**: a
real black car reflects sky and environment, so its most chromatic pixels clear
`CHROMA_MIN` and it gets a hue label instead of "black". A fraction-of-pixels
test does not separate them either — Refer-KITTI black sits at 18.3% chromatic
pixels against red's 30.7% and light's 18.2% (`exp16`). rmot3 separates cleanly
(red 19.4% vs white 1.0%) only because synthetic lighting is clean.

**So the original conservative gate was right for real data, and `color_classifier.py`
has been reverted to it.** It was never used by the rmot3 runs anyway — the
referring filter is disabled under `--grounded` ("query grounding scores all
candidates instead of filtering them"), so every rmot3 gain came from
`scene_graph.py`'s own classifier, which is a separate implementation.

Open: `scene_graph.py`'s classifier carries the same achromatic weakness and
would hit it if the grounded path is ever wired into Refer-KITTI. The promising
route is a **peer-relative chroma gate** — rank an object's chroma against the
other detections in the frame, the way the module already ranks lightness for
achromatic targets. Untested.

## Difficulty — quote per sequence, not the mean

| seq | med target area | med vis |
|---|---:|---:|
| cfg03_front | **2,196 px²** | 0.49 (30% <32px wide) |
| cfg13_front | 3,008 | 0.57 |
| cfg01_front | 4,180 | 0.46 |
| cfg05_front | 4,286 | **0.12** (57% frames <0.3) |
| cfg10_behind | 6,786 | 0.36 |
| others (6) | 6,676–20,468 | 0.42–0.65 |

`front` targets are systematically smaller → an aggregate reads a **difficulty
gap as a relational one**.

## Runs

| dir | valid? |
|---|---|
| `..._0709` | NO — crashed frame 1, printed all-zeros, exit 0 |
| `..._0712` | NO — 4/11 survived, averaged only those |
| `..._0722` | **YES, baseline 11/11** — SP 0.355 / SR 0.387 / DCR 0.608 / SID 9 |
| `rmot3_fixed_0803` | NO — slconfig race killed GPU-0; 5/11, front-skewed |
| `rmot3_allfixes_0808` | all fixes |

> **Trap:** `eval_carla.py` catches per-scenario exceptions and averages the
> survivors — a half-crashed run prints a summary that looks real. **Check
> `results/*.txt` == 11 before quoting anything.**

## Evaluate on the 6 unambiguous sequences, not all 11

`gt.json` `meta.unambiguous_frac` records how often the prompt has a unique
answer. Five sequences fail it, so scoring them against a single-target GT
measures nothing:

| sequence | `unambiguous_frac` |
|---|---:|
| cfg08_behind | **0.000** (never unique) |
| cfg10_behind | 0.120 |
| cfg06_behind | 0.127 |
| cfg05_front | 0.433 |
| cfg02_behind | 0.447 |
| cfg00, cfg01, cfg03, cfg04, cfg13, cfg14 | **1.000** |

Corroborated independently: in `exp7` the two worst sequences for relation
accuracy *on GT boxes* were cfg08 (50%) and cfg10 (73.8%) — the ambiguous ones.
Those were unanswerable prompts, not logic errors. The generator recorded the
problem, so those five can be regenerated.

**Grounding contribution — identical detector, tracker and thresholds:**

| | SP | SR | DCR | F1 |
|---|---:|---:|---:|---:|
| plain (no grounding) | 0.234 | 0.497 | **0.756** | 0.318 |
| **grounded** (colour gate + `mot20`) | **0.753** | **0.877** | **0.143** | **0.810** |

SP **+0.519**, DCR **−0.613**, F1 **+0.492**. Without grounding three quarters of
emissions land on the confuser — which is the point of the dataset, since the
confuser matches the target on class, colour and size and only the relation
separates them.

**Operating points (clean 6):**

| config | SP | SR | DCR | F1 |
|---|---:|---:|---:|---:|
| baseline (as found) | 0.321 | 0.330 | 0.663 | 0.325 |
| + CMC, fuse on | 0.691 | 0.601 | 0.208 | 0.643 |
| + `mot20`, no colour gate | 0.513 | 0.877 | 0.337 | 0.647 |
| + colour gate, fuse on | 0.818 | 0.601 | 0.165 | 0.693 |
| + colour gate, `match_thresh=0.95` | 0.806 | 0.722 | **0.099** | 0.762 |
| **+ colour gate, `mot20`** | 0.753 | **0.877** | 0.143 | **0.810** |

Lead with `gate + mot20` for overall performance; `match_thresh=0.95` is the
precision-oriented point and gives the best DCR, which is the metric that
isolates relational discrimination.

The two gates are separable and complementary: `mot20` alone raises recall and
*lowers* precision (0.513), the colour gate alone raises precision at unchanged
recall (0.818 / 0.601), and together they give both. `fuse_score` was blocking
true low-confidence detections; colour was the missing filter for the clutter
that removing it admitted.

**Earlier headline, on the clean 6:**

| run | SP | SR | DCR |
|---|---:|---:|---:|
| baseline (as found) | 0.321 | 0.330 | 0.663 |
| + relation sign & viewer-pref | 0.539 | 0.471 | 0.445 |
| **+ CMC** | **0.691** | 0.601 | **0.208** |
| + `mot20` (no `fuse_score`) | 0.513 | **0.877** | 0.337 |

cfg14 reaches SP 1.000 / SR 1.000 / DCR 0.000; cfg04 0.945 / 0.973 / 0.055.

## Identity: CMC fixed association; what is left is detection dropout

`eval/identity_metrics.py` counts, per GT object, every time it is given a new
id — the old SID counts a *predicted track* drifting between valid and invalid
GT, which is a different failure and stayed near zero while identity shattered.

| | reassignments | fragments |
|---|---:|---:|
| no CMC | 91 | 92 |
| **CMC** | **26** | **35** |

Controlled A/B, identical config: CMC alone gave **SP +0.072, DCR −0.125**.
Two sequences hold one id for the whole trajectory (purity 1.000).

Cause of the 26 that remain (`exp18`): **gap 65%, occlusion 23%, offscreen 12%,
avoidable association failure 0%.** CMC removed association error entirely; the
rest is the detector losing the object for a few frames while it is still
plainly visible (`minvis=0.45`).

### The hidden gate: `fuse_score`

`matching.fuse_score` makes the association cost `1 - IoU * det_score`, so with
`match_thresh=0.80` a match needs `IoU * det_score > 0.20`. **A detection below
0.20 confidence can never associate to an existing track, at any overlap** — it
is forced to start a new id. rmot3's front targets sit at median 0.15 (cfg03)
and 0.27 (cfg01), so they were structurally un-associable. `mot20=true` skips
`fuse_score` and lifts front recall 0.199 → 0.685.

Two further gates worth knowing: `buffer_size = int(frame_rate/30 * track_buffer)`,
so at 10 fps `track_buffer=120` is really **40 frames**; and
`det_thresh = track_thresh + 0.1`, so a *new* track needs 0.20 when
`track_thresh=0.10`.

### Colour gates the noise, the relation gates the confuser

With `fuse_score` off, recall rises but precision halves. The extra emissions
are **not** relational confusion — of the emitted candidates only **1.2%** were
the confuser. They are spurious boxes (32%) and unrelated traffic (30%).

`score_candidates` computed its `appearance_term` from the node's *detector
confidence*, so the colour the prompt asked for was never consulted. Measured
over the target candidates on the clean sequences:

| matched | % classified red |
|---|---:|
| target | **100.0%** |
| confuser | 99.8% |
| distractor | **14.7%** |
| matches no GT object | **34.8%** |
| bus | **0.0%** |

So a colour gate keeps every true target and removes most of the noise, and
being size-independent it does not discard the small distant targets a box-area
gate would. `attributes_hold()` in `query_grounding.py` implements it with the
same "``None`` means cannot judge" contract as `relation_holds`, and abstains on
candidates whose colour is unknown.

## Refer-KITTI cannot demonstrate relational grounding (`exp17`)

215 unique expressions, parsed with the Week-3 parser:

| category | count | share |
|---|---:|---:|
| **object anchor + relation** (what grounding is for) | **0** | **0.0%** |
| relation, no object anchor ("in front of *ours*", "moving", "parking") | 103 | 47.9% |
| no relation ("black cars", "left cars") | 99 | 46.0% |
| parse error — all `UnknownRelationError` | 13 | 6.0% |

Broken out by what the expression actually asks for:

| what the expression asks for | n | share |
|---|---:|---:|
| anchored to another **object** in the scene | **0** | **0.0%** |
| anchored to the ego camera | 4 | 1.9% |
| heading relative to the ego vehicle | 32 | 14.9% |
| own motion state (`moving`, `parking`, `turning`, `braking`) | 67 | 31.2% |
| attributes only | 99 | 46.0% |
| not parsed | 13 | 6.0% |

Region and colour cut across these: 114 expressions name a frame region and 80
name a colour.

Four expressions carry a binary spatial relation, and in all four the anchor is
the ego camera — `cars in front of the camera` and `cars in front of ours`, which
say the same thing. **No public RMOT benchmark tests object-anchored spatial
relations**, which is the motivation for rmot3, stated as a measurement rather
than an assertion.

That claim used to rest on a parser that rejected 49% of the benchmark, so it was
open to the objection that the missing anchors were simply unparsed. They were
not: coverage is now **94.0%** and the object-anchored count is **0**.

The 13 rejections do not hide one either. They ask for an ego-relative speed
comparison (4), a garment (3), an underspecified `horizon direction` (2), a
conjunction of region and motion (2), and a carried object (2). Only the last two
name a second entity at all — a bag, a pair of trousers — and neither is an
independently tracked object nor a spatial relation to one.

### The parser audit that produced those numbers

The first pass reported 105 rejections and described them as one class, "region
prompts". That was wrong twice over — they were four classes, and the rejections
were the *lesser* problem. Auditing all 215 parses, not just the failures, turned
up three silent corruptions in prompts the parser **accepted**:

| silent failure | n | example | was | should be |
|---|---:|---|---|---|
| modifier absorbed into the class | 13 | `parking cars` | class `"parking car"` | class `car` + relation `stationary` |
| colour dropped entirely | 25 | `left cars in black` | `{car, {}}` | colour `black`, region `left` |
| constraint dropped entirely | 6 | `cars which are faster than ours` | `{car, {}}` | raise — no such relation |

These matter more than a rejection: the class string is what goes into the
detector caption, so `parking cars` was prompting GroundingDINO with
`"parking car"`. And a dropped constraint turns a hard prompt into an easy one
and then scores the result as a win.

**Root cause, common to all of them:** Refer-KITTI expressions are article-less
lowercase fragments, which spaCy tags unreliably — in `left cars in black` it
reads "left" as the ROOT verb *leave* with "cars" as its object, putting both
"left" and "black" outside every check the parser performed. The parser trusted
`pos_`/`dep_` tags (`dep_ == "amod"`, `pos_ == "VERB"`) that simply do not hold
on this input. The fix is to look modifiers up in the relation and attribute
lexicons **regardless of how they were tagged**, and to scan the head's whole
left subtree rather than its direct children.

Changes, all in `eval/query_parser.py`:

- `_premodifiers` — every token left of the head, plus the `_misparsed_head`
  spaCy invented, so a mis-tag can no longer hide a modifier.
- `_relation_from_modifier` — POS-free lexicon lookup; catches the gerunds
  tagged as compound nouns (`parking cars`) that `dep_ == "amod"` missed.
- `_color_from_prep` / `_attrs_from_relcl` — `cars in black` and `cars which are
  black` now fill `attrs["color"]`, exactly as `black cars` already did.
- `_region_from_prep` + `REGION_SET` — viewer-relative regions (below).
- `_check_unmapped` — no longer rejects a preposition that merely *introduces*
  an already-matched relation phrase. `cars with the counter direction of ours`
  was matching `counter_direction` and then raising on the "with", throwing away
  a successful parse (16 expressions).
- `EGO_TOKENS` += `camera` — `cars in front of the camera` was parsed as an
  anchor on an object of class `"camera"`, which no detector emits and no
  tracker can supply, while `cars in front of ours` was correctly flagged
  ego-relative. The two say the same thing. This is what takes the
  object-anchored count from 2 to 0.

### Schema change: `region` on the entity

`left cars` silently parked "left" in `attrs["other"]` (which only feeds the
detector caption) while `cars in the left` raised — the same constraint, handled
two opposite ways, neither of them enforcing anything. Regions are now a
first-class entity field:

```
left cars           ->  {"class": "car", "attrs": {}, "region": "left"}
cars in the left    ->  {"class": "car", "attrs": {}, "region": "left"}
cars in the top left->  {"class": "car", "attrs": {}, "region": "top-left"}
```

`REGION_SET` is sourced from `scene_graph._SPATIAL_KEYWORDS` and the label format
from `_region_label`, so a parsed region is directly comparable to
`node["region"]` — the same discipline `COLOR_SET` already follows. The field is
**omitted when the prompt has no region**, so every prompt the Week-3 contract
pinned is byte-identical; this is an additive change, but it is still a change to
the frozen contract and the Week-4 association term has to know the field exists.

### Result

| | before | after |
|---|---:|---:|
| parses | 110 / 215 (51.2%) | **202 / 215 (94.0%)** |
| silently corrupted | 44 | **0** |
| `tests/test_query_parser.py` | 204 | **261** |

The 13 that still raise are genuinely unsupported and each names why:
ego-relative speed (`cars which are faster than ours`, 4 — no such relation in
the vocabulary), a garment (`pedestrian in the pants`, 3), `horizon direction`
(2 — meaning is ambiguous), a conjunction (`cars which are in the left and
turning`, 2), and possession (`women holding a bag`, 2). Rejecting these is the
point: the guard exists so an unrepresentable constraint is never silently
dropped and scored as a win.

**What this does and does not buy.** rmot3 numbers are unchanged — its two
prompts (`the red sedan {behind, in front of} the bus`) parse identically before
and after, and the fixes target surface forms rmot3 never uses. The value is
external validity: the "no benchmark tests object-anchored relations" claim no
longer depends on a parser that rejected half of Refer-KITTI.

**Still not run: Refer-KITTI `--grounded`.** Coverage is no longer the blocker,
but *none* of the 202 parses carries an object anchor, so `score_candidates`
would return 0.0 for the relation term throughout and `select_answers` would
pass every candidate through. The plain path already applies
`use_spatial_filter` / `use_color_filter` to the same information. Running it
would measure the plain path with extra machinery attached. The relational claim
still needs the CARLA sweep.

**Open — `region` is parsed but not consumed.** The field now reaches the Query,
and `SceneGraphMissionFilter` already computes `node["region"]` in the same
vocabulary, but nothing joins them: the Week-4 association term is where a
parsed region would become a score. Until then a region prompt parses correctly
and is then ignored, which is honest but not yet useful.

## Open

1. Object-centric relation from monocular tracking — 43.9% with perfect headings.
2. `_depth_relation` prefers object-centric over the better fallback. Untested: flip preference, or gate on heading reliability.
3. Identity: 23 track IDs for one target/300 frames (ByteTrack, no appearance). SP/SR/DCR are per-frame IoU-matched — identity affects **only SID**.
4. `query_grounding.py:190` sends 0–0 ties to `ROLE_TARGET`. Latent only (0% empty phrases at 0.40). Untouched — Week-3 schema is frozen.
5. No CARLA/rmot3 Optuna tuner exists. `text_threshold` is the highest-impact param.

## Repro

```bash
python3 eval/eval_carla.py --carla_scenarios dataset/rmot3 \
    --worker clean --grounded --fp16 --devices 0,1 --save_video \
    --text_threshold 0.40 --no-visualize_scene_graph --outdir outputs/<name>
```

`--worker clean` required: `--grounded` hard-errors on `simple`
(`eval_carla.py:565`), which has no query grounding at all.
