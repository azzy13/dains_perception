"""Record RQ4 viewpoint sequences in CARLA: rmot3's scenarios seen from a chosen direction.

Script form of notebooks_debug/03_record_rmot.ipynb.  Everything between the
"notebook cell" markers is that notebook's code, copied verbatim except where
marked `# RQ4:`, so boxes, visibility, slot checks and gt.json are produced
exactly as for rmot3.  What is new is the camera: instead of a hand-flown path
(cameras.json / drone_paths.json, not on this machine) the procedural
road-corridor drone is placed at a fixed bearing to the convoy:

  following  behind the convoy looking along its travel   (rmot3's view)
  oncoming   ahead of the convoy looking back at it
  side       abeam of the convoy, looking across the road

The relation label ("behind the bus") is intrinsic to the bus in every case --
slot_state measures it along the bus's own route -- so it is valid for any view.

Needs a CARLA 0.9.15 server on --host/--port and the `carla` conda env:
  ~/miniconda3/envs/carla/bin/python tools/record_rq4.py --viewpoint oncoming --smoke
"""
import argparse
import carla
import datetime
import json
import math
import os
import queue
import random
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--viewpoint', choices=('following', 'oncoming', 'side', 'flown'), required=True,
                help="'flown' replays the hand-flown rmot3 paths (re-records rmot3)")
ap.add_argument('--paths', default='docs/deps/drone_paths.json', help='hand-flown paths for --viewpoint flown')
ap.add_argument('--configs', nargs='*', default=None, help='cfgNN ids (default: all 15)')
ap.add_argument('--scenario', choices=('behind', 'front', 'alternate'), default='alternate')
ap.add_argument('--out', default='dataset/rq4', help='root; sequences go in <out>/<viewpoint>/')
ap.add_argument('--frames', type=int, default=300)
ap.add_argument('--standoff', type=float, default=38.0, help='m from the convoy, horizontally (rmot3 median)')
ap.add_argument('--height', type=float, default=29.0, help='m above the road (rmot3 median)')
ap.add_argument('--host', default='localhost')
ap.add_argument('--port', type=int, default=2000)
ap.add_argument('--tm_port', type=int, default=8000)
ap.add_argument('--smoke', action='store_true', help='12 frames, preview image only, no dataset written')
ap.add_argument('--overwrite', action='store_true')
args = ap.parse_args()

# ---- notebook cell 2 (connection), parametrised ----
MAP_NAME = 'Town10HD_Opt'
TM_PORT = args.tm_port
client = carla.Client(args.host, args.port)
client.set_timeout(200.0)
if MAP_NAME in client.get_world().get_map().name:
    world = client.reload_world()
else:
    world = client.load_world(MAP_NAME)
carla_map = world.get_map()
bp_lib = world.get_blueprint_library()
spawn_points = carla_map.get_spawn_points()
tm = client.get_trafficmanager(TM_PORT)
print(carla_map.name, '--', len(spawn_points), 'spawn points', '| server', client.get_server_version())

# ---- notebook 03_record_rmot.ipynb, cell 4 ----
# reproduced from notebook 01, do not change
SEED       = 20260731  # the camera configs; cfgNN <-> spawn_idx depends on this
N_CONFIGS  = 15

# this notebook
TRAFFIC_SEED = 100  # ambient traffic only, independent of the camera table

FPS          = 10
SEQ_SECONDS  = 30.0
N_FRAMES     = 12 if args.smoke else args.frames  # RQ4: from the command line
WARMUP_TICKS = 80  # 8 s to reach speed and close the gaps; discarded.

WIDTH, HEIGHT, FOV = 1920, 1080, 90  # FOV 90 matches the spectator you flew with
RED = '180,20,20'

CONVOY_KMH   = 24.0  # the convoy leader; ~6.7 m/s -> ~200 m of road in 30 s
FOLLOW_GAIN  = 1.6  # followers ask for this much more speed so they close up
CONVOY_GAP   = 12.0  # metres *requested* between neighbours, and the spacing they spawn at.
PATH_LEN     = 450.0  # route length; must comfortably exceed the distance travelled
PATH_NODE_M  = 15.0  # spacing of the nodes handed to TrafficManager.set_path

N_TRAFFIC     = 40  # ambient vehicles, spawned near the route
TRAFFIC_POOL  = 90  # nearest-to-route spawn points considered
TRAFFIC_CLEAR = 10.0  # m of clear road left around the convoy at spawn.
TRAFFIC_SPEED = 10.0  # % slower than the limit, global

# Running reds keeps a 30 s sequence moving instead of parking it at a junction for 20
# s.
IGNORE_LIGHTS_CONVOY = 100

# slot_ok: is the target still where the prompt says it is?
SLOT_LATERAL = 2.5  # m off the bus's own axis before it stops being "the same lane"
SLOT_MAX_GAP = 45.0  # m along the road before it stops being "behind the bus".

MAX_ANNO_DIST = 80.0  # vehicles further than this from the camera are not annotated
MIN_BOX_PX    = 4.0  # clipped boxes narrower/shorter than this are dropped

OUT_ROOT     = os.path.join(args.out, args.viewpoint)  # RQ4
CAMERAS_PATH = 'cameras.json'

SCENARIOS = {
    'behind': {'id': 1, 'relation': 'behind',
               'prompt': 'the red sedan behind the bus',
               'description': 'Bus leads, red sedan follows in the same lane; '
                              'target is the vehicle behind the bus.'},
    'front':  {'id': 2, 'relation': 'in_front_of',
               'prompt': 'the red sedan in front of the bus',
               'description': 'Red sedan leads, bus follows in the same lane; '
                              'target is the vehicle in front of the bus.'},
}

WEATHER = dict(cloudiness=0.0, precipitation=0.0, precipitation_deposits=0.0,
               wind_intensity=10.0, sun_azimuth_angle=220.0, sun_altitude_angle=60.0,
               fog_density=0.0, fog_distance=0.0, wetness=0.0)

USE_FAST_SAVE = True  # carla.Image.save_to_disk (C++) instead of PIL; ~3x faster
ROUTE_MODE    = 'path'  # 'path' -> tm.set_path (exact); 'route' -> tm.set_route turns

# the road-corridor drone camera The first sweep held one world-space vector from the
# bus for all 300 frames.
RAIL_STEP    = 2.0  # m between route polyline nodes; the camera rides the same one
# m of rail laid up-road of the bus's spawn point, so a chase camera has somewhere to sit on frame 0 (max flown |along| is 33)
RAIL_BACK_M  = 80.0
CAM_LAT_MAX  = 5.0  # m either side of the lane centre the drone may sit
CAM_H_MIN    = 12.0  # m above the road: clears vans, street furniture, most trees
CAM_H_MAX    = 45.0
CAM_LIFT_LADDER = (0.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0)  # rise to clear
CAM_PULL_LADDER = (1.0, 0.85, 0.7, 0.55, 0.42, 0.3)  # close in to clear
CAM_LAT_LADDER  = (1.0, 0.4, 0.0, -0.7, -1.0)  # swing across to clear
CAM_SMOOTH   = 0.45  # exponential smoothing of the chosen pose; 1.0 = none
CAM_MAX_STEP = 6.0  # m the drone may travel in one frame after smoothing
CONVOY_FRAME_MARGIN = 14.0  # m of clear air the drone keeps behind the rearmost convoy vehicle.
CONVOY_FRAME_H = 0.9  # and at least this multiple of the drone's altitude.

# Clearance is two-tier.
HARD_LABELS  = ('Buildings', 'Walls', 'Fences', 'Static', 'Poles')
SOFT_LABELS  = ('Vegetation',)
BOX_PAD      = 1.5  # m of clearance demanded around the camera itself
LOS_PAD      = 0.4  # m of clearance demanded along the line of sight
LOS_SAMPLES  = 20

# the planted confuser A second red sedan, the same model and the same colour as the
# target, held on the OPPOSITE side of the bus.
CONFUSER_GAP   = CONVOY_GAP  # mirrored, so neither sedan is nearer the bus than the other
# m along the bus axis before a sedan is *clearly* fore or aft of it; the bus is ~12.5 m long, half-length 6.25
SLOT_MIN_CLEAR = 8.0

# Parked cars baked into Town10HD are level geometry, not actors, so they are never
# annotated -- and one of them is red.
HIDE_PARKED_PROPS  = True
PARKED_PROP_LABELS = ('Car', 'Truck', 'Motorcycle', 'Bicycle')

# instance segmentation CARLA 0.9.15's instance-seg image does NOT encode actor.id.
VEHICLE_TAGS    = (14, 15, 16, 18, 19)  # Car, Truck, Bus, Motorcycle, Bicycle
KEY_VOTE_MIN_PX = 20  # a vote needs this many pixels of the key inside the box
KEY_VOTE_INSIDE = 0.6  # and this share of that key's whole-frame pixels


# ---- notebook 03_record_rmot.ipynb, cell 5 ----
# The seeded config table, reproduced exactly as notebook 01 builds it.
_rng = random.Random(SEED)
_spawn_choices = _rng.sample(range(len(spawn_points)), N_CONFIGS)

CONFIGS = [{
    'config_id': f'cfg{i:02d}',
    'spawn_idx': _spawn_choices[i],
    'fwd_off'  : _rng.uniform(2.0, 9.0),
    'camera'   : None,
    'scenario' : None,
} for i in range(N_CONFIGS)]

CONFIG_BY_ID = {c['config_id']: c for c in CONFIGS}


# RQ4: the hand-flown camera table (cameras.json) and its report are not used;
# the camera is the procedural ViewpointRail below.  Scenario per config alternates
# down the table as in the notebook, unless --scenario fixes it.
SCENARIO_CYCLE = ['behind', 'front']
for _k, _c in enumerate(CONFIGS):
    _c['scenario'] = (SCENARIO_CYCLE[_k % 2] if args.scenario == 'alternate'
                      else args.scenario)


# ---- notebook 03_record_rmot.ipynb, cell 7 ----
def enter_sync():
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = 1.0 / FPS
    world.apply_settings(s)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(TRAFFIC_SEED)
    tm.global_percentage_speed_difference(TRAFFIC_SPEED)
    print(f'sync mode ON at {FPS} fps -- the CARLA window will only advance on tick()')


def exit_sync():
    tm.set_synchronous_mode(False)
    s = world.get_settings()
    s.synchronous_mode = False
    s.fixed_delta_seconds = None
    world.apply_settings(s)
    print('async mode -- the CARLA window is live again')


def apply_weather():
    w = world.get_weather()
    for k, v in WEATHER.items():
        setattr(w, k, v)
    world.set_weather(w)


enter_sync()
apply_weather()
world.tick()


# ---- notebook 03_record_rmot.ipynb, cell 9 ----
def find_bp(*names):
    for n in names:
        hits = bp_lib.filter(n)
        if hits:
            return hits[0]
    raise RuntimeError(f'no blueprint matching {names}')


def is_reddish(rgb):
    """'180,20,20' -> True."""
    try:
        r, g, b = (int(v) for v in rgb.split(','))
    except (ValueError, AttributeError):
        return False
    return r >= 90 and r >= g * 1.4 and r >= b * 1.4


def vehicle_class(actor):
    if 'fusorosa' in actor.type_id or 't2' in actor.type_id:
        return 'bus'
    return 'motorcycle' if int(actor.attributes.get('number_of_wheels', 4)) == 2 else 'car'


# Cars only: no second bus, no truck that reads as one, no bicycles.
AMBIENT_BPS = [b for b in bp_lib.filter('vehicle.*')
               if b.has_attribute('base_type')
               and b.get_attribute('base_type').as_str() == 'car']

TARGET_BP_NAME = 'vehicle.tesla.model3'  # the red sedan
BUS_BP_NAMES   = ('vehicle.mitsubishi.fusorosa', 'vehicle.volkswagen.t2', '*bus*')


def paint_non_red(bp, rng):
    """Pick a recommended colour that is not red."""
    if not bp.has_attribute('color'):
        return
    vals = [v for v in bp.get_attribute('color').recommended_values if not is_reddish(v)]
    if vals:
        bp.set_attribute('color', rng.choice(vals))


def clear_vehicles():
    ids = [a.id for a in world.get_actors().filter('*vehicle*')]
    if ids:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
        world.tick()


print(f'{len(AMBIENT_BPS)} ambient car blueprints '
      f'(of {len(bp_lib.filter("vehicle.*"))} vehicles)')

# The confuser is the *same* blueprint and the same red as the target.
CONFUSER_BP_NAME = TARGET_BP_NAME


def hide_parked_props():
    """Hide the parked vehicles baked into the map."""
    ids = set()
    for label in PARKED_PROP_LABELS:
        lab = getattr(carla.CityObjectLabel, label, None)
        if lab is None:
            continue
        ids |= {o.id for o in world.get_environment_objects(lab)}
    if ids:
        world.enable_environment_objects(ids, False)
    return len(ids)


if HIDE_PARKED_PROPS:
    print(f'{hide_parked_props()} parked vehicle props hidden '
          f'({", ".join(PARKED_PROP_LABELS)})')


# ---- notebook 03_record_rmot.ipynb, cell 11 ----
def build_projection_matrix(w, h, fov):
    focal = w / (2.0 * np.tan(fov * np.pi / 360.0))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K


def get_image_point(loc, K, w2c):
    point = np.array([loc.x, loc.y, loc.z, 1])
    point_camera = np.dot(w2c, point)
    # UE4 -> standard camera coords: (x, y, z) -> (y, -z, x)
    point_camera = [point_camera[1], -point_camera[2], point_camera[0]]
    point_img = np.dot(K, point_camera)
    point_img[0] /= point_img[2]
    point_img[1] /= point_img[2]
    return point_img[0:2]


def camera_xyz(loc, w2c):
    """3D position in camera frame: x=right, y=down, z=forward (metres)."""
    p = np.dot(w2c, np.array([loc.x, loc.y, loc.z, 1]))
    return np.array([p[1], -p[2], p[0]])


K = build_projection_matrix(WIDTH, HEIGHT, FOV)


def bbox_center_world(actor):
    """The bounding box centre in world coordinates."""
    tf = actor.get_transform()
    b  = actor.bounding_box.location
    f, r, u = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
    return carla.Location(x=tf.location.x + f.x * b.x + r.x * b.y + u.x * b.z,
                          y=tf.location.y + f.y * b.x + r.y * b.y + u.y * b.z,
                          z=tf.location.z + f.z * b.x + r.z * b.y + u.z * b.z)


# ---- notebook 03_record_rmot.ipynb, cell 13 ----
def yaw_delta(a, b):
    """Smallest angle between two yaws, degrees, unsigned."""
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def build_path(start_wp, length_m, back_m=0.0, node_step=PATH_NODE_M, walk_step=RAIL_STEP):
    """Walk the lane, preferring the straightest branch at every branch point."""
    fwd, total = [start_wp], 0.0
    while total < length_m:
        nxt = fwd[-1].next(walk_step)
        if not nxt:
            break
        cur = fwd[-1].transform.rotation.yaw
        fwd.append(min(nxt, key=lambda n: yaw_delta(n.transform.rotation.yaw, cur)))
        total += walk_step

    back = [start_wp]
    while (len(back) - 1) * walk_step < back_m:
        prv = back[-1].previous(walk_step)
        if not prv:
            break
        cur = back[-1].transform.rotation.yaw
        back.append(min(prv, key=lambda n: yaw_delta(n.transform.rotation.yaw, cur)))

    rail = list(reversed(back[1:])) + fwd
    i0   = len(back) - 1

    stride = max(1, int(round(node_step / walk_step)))
    nodes  = [w.transform.location for w in fwd[stride::stride]]
    return nodes, total, rail, i0


def opposite(relation):
    return 'in_front_of' if relation == 'behind' else 'behind'


def slot_waypoints(wp, relation, gap=CONVOY_GAP):
    """Candidate placements for a sedan, best first."""
    ref  = wp.transform.rotation.yaw
    same = wp.lane_id < 0
    out  = []
    for extra in (0.0, 3.0, -3.0, 6.0, 9.0, -6.0, 13.0, 18.0):
        d = gap + extra
        if d < 8.0:  # closer than this and it fouls the bus body
            continue
        for w in (wp.previous(d) if relation == 'behind' else wp.next(d)):
            out.append((w, d))
    # Alignment outranks everything: a sedan 90 deg across a cross street is not "behind
    # the bus" in any sense, whereas one inside a junction at least reads correctly.
    out.sort(key=lambda t: (yaw_delta(t[0].transform.rotation.yaw, ref) > 45.0,
                            t[0].is_junction,
                            (t[0].lane_id < 0) != same,
                            abs(t[1] - gap),
                            yaw_delta(t[0].transform.rotation.yaw, ref)))
    return [w for w, _ in out]


def slot_is_clean(wp, relation, gap=CONVOY_GAP):
    """Does this config have any non-junction, lane-aligned slot at all?."""
    ref = wp.transform.rotation.yaw
    for w in slot_waypoints(wp, relation, gap):
        if not w.is_junction and yaw_delta(w.transform.rotation.yaw, ref) <= 45.0:
            return True
    return False


def convoy_anchor(wp, relation, max_shift=44.0, step=4.0):
    """Slide the bus along its own lane until both sedan slots sit on open aligned road."""
    def clean(w):
        return slot_is_clean(w, relation) and slot_is_clean(w, opposite(relation))

    if clean(wp):
        return wp, 0.0
    d = step
    while d <= max_shift:
        for branches, sign in ((wp.next(d), 1.0), (wp.previous(d), -1.0)):
            for c in branches:
                if (not c.is_junction
                        and yaw_delta(c.transform.rotation.yaw,
                                      wp.transform.rotation.yaw) <= 45.0
                        and clean(c)):
                    return c, sign * d
        d += step
    return wp, 0.0  # nothing on this stretch; caller records it and carries on


class RailFrame:
    """Arc-length coordinates along the convoy's route."""

    def __init__(self, rail):
        self.P = np.array([[w.transform.location.x, w.transform.location.y,
                            w.transform.location.z] for w in rail])
        y = np.radians(np.array([w.transform.rotation.yaw for w in rail]))
        self.F = np.stack([np.cos(y), np.sin(y), np.zeros_like(y)], axis=1)
        self.R = np.stack([-np.sin(y), np.cos(y), np.zeros_like(y)], axis=1)
        self.k = 0

    def advance(self, loc, back=12, ahead=60):
        """Track the anchor (the bus) forward along the rail, searching only a window around the last match."""
        lo = max(0, self.k - back)
        hi = min(len(self.P), self.k + ahead)
        p  = np.array([loc.x, loc.y, loc.z])
        self.k = lo + int(np.linalg.norm(self.P[lo:hi] - p, axis=1).argmin())
        return self.k

    def near(self, loc, k, span):
        """`(metres along the rail, signed offset from the lane centre)` for a point, searched only within `span` metres of rail index `k`."""
        w  = max(1, int(span / RAIL_STEP))
        lo = max(0, k - w)
        hi = min(len(self.P), k + w + 1)
        p  = np.array([loc.x, loc.y, loc.z])
        j  = lo + int(np.linalg.norm(self.P[lo:hi] - p, axis=1).argmin())
        d  = p - self.P[j]
        return j * RAIL_STEP + float(d @ self.F[j]), float(d @ self.R[j])


# ---- notebook 03_record_rmot.ipynb, cell 15 ----
class SpawnFailed(RuntimeError):
    """A slot landed somewhere solid, or the lane ran out."""


def lift(tf, dz=0.3):
    return carla.Transform(
        carla.Location(tf.location.x, tf.location.y, tf.location.z + dz), tf.rotation)


def spawn_convoy(cfg, scenario):
    """Bus + two red sedans on one lane, all three on the same TM path."""
    rel    = SCENARIOS[scenario]['relation']
    anchor = spawn_points[cfg['spawn_idx']]
    wp0    = carla_map.get_waypoint(anchor.location, project_to_road=True,
                                    lane_type=carla.LaneType.Driving)
    # Slide off a junction mouth if this spawn point sits on one.
    wp, shift = convoy_anchor(wp0, rel)
    anchor = wp.transform

    # The convoy covers SEQ_SECONDS * speed metres.
    nodes, plen, rail, i0 = build_path(wp, PATH_LEN, back_m=RAIL_BACK_M)
    needed = SEQ_SECONDS * (CONVOY_KMH / 3.6)
    if plen < needed * 0.6:
        raise SpawnFailed(f'route is only {plen:.0f} m, needs ~{needed:.0f} m '
                          '-- the lane runs out')

    bus_bp = find_bp(*BUS_BP_NAMES)
    red_bp = find_bp(TARGET_BP_NAME)
    red_bp.set_attribute('color', RED)

    actors = []
    try:
        bus = world.try_spawn_actor(bus_bp, lift(anchor))
        if bus is None:
            raise SpawnFailed('bus blocked at its spawn point')
        actors.append(bus)

        def place(relation, gap, what):
            for w in slot_waypoints(wp, relation, gap):
                a = world.try_spawn_actor(red_bp, lift(w.transform))
                if a is not None:
                    return a
            raise SpawnFailed(f'{what} blocked in every {relation} slot on this lane')

        target   = place(rel, CONVOY_GAP, 'target sedan')
        actors.append(target)
        confuser = place(opposite(rel), CONFUSER_GAP, 'confuser sedan')
        actors.append(confuser)

        # Up-road first.
        chain = ([confuser, bus, target] if rel == 'behind'
                 else [target, bus, confuser])

        for a in chain:
            a.set_autopilot(True, TM_PORT)
            tm.auto_lane_change(a, False)  # a lane change breaks the slot
            tm.ignore_lights_percentage(a, IGNORE_LIGHTS_CONVOY)
            if ROUTE_MODE == 'path':
                tm.set_path(a, nodes)
            else:
                tm.set_route(a, ['Straight'] * 24)

        tm.set_desired_speed(chain[0], CONVOY_KMH)
        tm.distance_to_leading_vehicle(chain[0], 8.0)
        for a in chain[1:]:
            tm.set_desired_speed(a, CONVOY_KMH * FOLLOW_GAIN)
            tm.distance_to_leading_vehicle(a, CONVOY_GAP)

        roles = {bus.id: 'bus', target.id: 'target', confuser.id: 'confuser'}
        return (actors, roles, nodes, rail, i0, bus, target, confuser,
                {'anchor_shift_m': round(shift, 1),
                 'target_slot_junction': bool(slot_waypoints(wp, rel)[0].is_junction),
                 'confuser_slot_junction':
                     bool(slot_waypoints(wp, opposite(rel))[0].is_junction)})
    except Exception:
        destroy(actors)
        raise


def destroy(actors):
    ids = [a.id for a in (actors or [])]
    if ids:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)


# ---- notebook 03_record_rmot.ipynb, cell 17 ----
def spawn_traffic(path, keep_clear, rng, n=N_TRAFFIC):
    """Autopilot vehicles near the route."""
    scored = sorted(spawn_points,
                    key=lambda sp: min(sp.location.distance(l) for l in path))
    pool = scored[:TRAFFIC_POOL]
    rng.shuffle(pool)

    out = []
    for sp in pool:
        if len(out) >= n:
            break
        if any(sp.location.distance(l) < TRAFFIC_CLEAR for l in keep_clear):
            continue  # do not box the convoy in
        bp = rng.choice(AMBIENT_BPS)
        paint_non_red(bp, rng)
        a = world.try_spawn_actor(bp, sp)
        if a is None:
            continue
        a.set_autopilot(True, TM_PORT)
        out.append(a)
    return out


# ---- notebook 03_record_rmot.ipynb, cell 19 ----
for _old in list(world.get_actors().filter('sensor.camera.*')):
    _old.destroy()


def make_cam(bp_name):
    bp = bp_lib.find(bp_name)
    bp.set_attribute('image_size_x', str(WIDTH))
    bp.set_attribute('image_size_y', str(HEIGHT))
    bp.set_attribute('fov', str(FOV))
    return world.spawn_actor(bp, carla.Transform(carla.Location(z=200.0),
                                                 carla.Rotation(pitch=-90.0)))


rgb_cam = make_cam('sensor.camera.rgb')
seg_cam = make_cam('sensor.camera.instance_segmentation')

rgb_q, seg_q = queue.Queue(), queue.Queue()
rgb_cam.listen(rgb_q.put)
seg_cam.listen(seg_q.put)
print('cameras', rgb_cam.id, seg_cam.id)


# ---- notebook 03_record_rmot.ipynb, cell 20 ----
# the obstacle map
def _level_boxes(labels):
    out = []
    for name in labels:
        lab = getattr(carla.CityObjectLabel, name, None)
        if lab is None:
            continue
        for b in world.get_level_bbs(lab):
            if b.location.z + b.extent.z < 2.0:  # kerbs, markings, low clutter
                continue
            if max(b.extent.x, b.extent.y) < 0.6:  # twigs, bollards
                continue
            if b.extent.x > 400.0 or b.extent.y > 400.0:  # the map backdrop, not a wall
                continue
            out.append(b)
    return out


def build_obstacles():
    """Everything solid the drone must not fly into or watch the bus through, as oriented boxes."""
    hard, soft = _level_boxes(HARD_LABELS), _level_boxes(SOFT_LABELS)
    boxes = hard + soft
    y = np.radians(np.array([b.rotation.yaw for b in boxes]))
    return {
        'c'   : np.array([[b.location.x, b.location.y, b.location.z] for b in boxes]),
        'e'   : np.array([[b.extent.x, b.extent.y, b.extent.z] for b in boxes]),
        'cos' : np.cos(y), 'sin': np.sin(y),
        'hard': np.arange(len(boxes)) < len(hard),
    }


OBSTACLES = build_obstacles()


def local_obstacles(P, pad=90.0):
    """The subset near one route."""
    lo, hi = P.min(0) - pad, P.max(0) + pad
    k = np.all((OBSTACLES['c'][:, :2] >= lo[:2]) & (OBSTACLES['c'][:, :2] <= hi[:2]), 1)
    return {key: v[k] for key, v in OBSTACLES.items()}


def _occupied(pts, obs, pad):
    """(n_points, n_boxes) bool -- is each point inside each padded box?"""
    d  = pts[:, None, :] - obs['c'][None, :, :]
    lx =  d[:, :, 0] * obs['cos'] + d[:, :, 1] * obs['sin']
    ly = -d[:, :, 0] * obs['sin'] + d[:, :, 1] * obs['cos']
    return ((np.abs(lx) <= obs['e'][:, 0] + pad) &
            (np.abs(ly) <= obs['e'][:, 1] + pad) &
            (np.abs(d[:, :, 2]) <= obs['e'][:, 2] + pad))


print(f"obstacle map: {int(OBSTACLES['hard'].sum())} hard "
      f"({', '.join(HARD_LABELS)}) + {int((~OBSTACLES['hard']).sum())} soft "
      f"({', '.join(SOFT_LABELS)})")


# the shot
def shot_frame(cfg):
    """The flown pose as `(along, lateral, height)` in the *road* frame at the bus spawn point."""
    lx, ly, lz = cfg['camera']['location']
    a = spawn_points[cfg['spawn_idx']]
    dx, dy, dz = lx - a.location.x, ly - a.location.y, lz - a.location.z
    yaw = math.radians(a.rotation.yaw)
    fx, fy = math.cos(yaw), math.sin(yaw)
    return dx * fx + dy * fy, dx * -fy + dy * fx, dz


def look_at(src, dst):
    dx, dy, dz = dst.x - src.x, dst.y - src.y, dst.z - src.z
    return carla.Rotation(pitch=math.degrees(math.atan2(dz, math.hypot(dx, dy))),
                          yaw=math.degrees(math.atan2(dy, dx)),
                          roll=0.0)  # level horizon, always


class DroneRail:
    """The follow camera, riding the convoy's own route polyline."""

    LADDER = [(lift, pull, lat) for lift in CAM_LIFT_LADDER
              for pull in CAM_PULL_LADDER for lat in CAM_LAT_LADDER]

    def reset(self):
        """Pose is computed from the bus's live position, so there is no index to rewind."""
        pass

    def __init__(self, cfg, rail, i0, convoy):
        """`rail` is the `RailFrame` built from the convoy's own route; `convoy` is the three vehicles that have to stay in shot."""
        along, lat, h = shot_frame(cfg)
        self.along  = along
        self.lat    = float(np.clip(lat, -CAM_LAT_MAX, CAM_LAT_MAX))
        self.h      = float(np.clip(h, CAM_H_MIN, CAM_H_MAX))
        self.flown  = (along, lat, h)
        self.rail   = rail
        rail.k      = i0
        self.convoy = list(convoy)
        self.P, self.R = rail.P, rail.R
        self.obs    = local_obstacles(self.P)
        self.pos    = None
        self.stats  = {'hard_blocked': 0, 'foliage': 0, 'lifted': 0, 'pulled': 0}

    def pose(self, bus, lead=1.0 / FPS):
        """Where the drone should be this tick."""
        v   = bus.get_velocity()
        kb  = self.rail.advance(bus.get_transform().location)

        s_bus = kb * RAIL_STEP
        offs  = [self.rail.near(a.get_transform().location, kb,
                                SLOT_MAX_GAP + 20.0)[0] - s_bus
                 for a in self.convoy]
        margin = max(CONVOY_FRAME_MARGIN, CONVOY_FRAME_H * self.h)
        along  = self.choose_along(offs, margin)  # RQ4: was min(self.along, min(offs) - margin)

        cs  = [bbox_center_world(a) for a in self.convoy]
        aim = np.array([sum(c.x for c in cs) / len(cs) + v.x * lead,
                        sum(c.y for c in cs) / len(cs) + v.y * lead,
                        sum(c.z for c in cs) / len(cs) + v.z * lead])

        n    = len(self.P)
        ks   = np.clip([kb + int(round(along * pull / RAIL_STEP))
                        for _, pull, _ in self.LADDER], 0, n - 1)
        lats = np.array([[self.lat * f] for _, _, f in self.LADDER])
        zs   = np.array([[0.0, 0.0, min(self.h + l, CAM_H_MAX)]
                         for l, _, _ in self.LADDER])
        cand = self.P[ks] + self.R[ks] * lats + zs

        def clear(sub):
            """`(clear of everything, clear of the hard obstacles)` per candidate."""
            occ = _occupied(sub, self.obs, BOX_PAD)
            t   = np.linspace(0.07, 0.93, LOS_SAMPLES)[None, :, None]
            seg = sub[:, None, :] + (aim[None, None, :] - sub[:, None, :]) * t
            los = _occupied(seg.reshape(-1, 3), self.obs, LOS_PAD).reshape(
                len(sub), LOS_SAMPLES, -1)
            hard = self.obs['hard']
            return (~occ.any(1) & ~los.any((1, 2)),
                    ~(occ & hard).any(1) & ~(los & hard).any((1, 2)))

        # Rung 0 -- hold station, undisturbed -- clears on the great majority of frames,
        # and testing it alone costs 1/210th of the full ladder.
        if clear(cand[:1])[0][0]:
            j = 0
        else:
            free_all, free_hard = clear(cand)
            if free_all.any():
                j = int(np.argmax(free_all))
            elif free_hard.any():
                j = int(np.argmax(free_hard))
                self.stats['foliage'] += 1  # a tree is in the way, not a wall
            else:
                j = 0
                self.stats['hard_blocked'] += 1  # nothing clears; hold station
        lift_m, pull_f, _ = self.LADDER[j]
        self.stats['lifted'] += lift_m > 0.0
        self.stats['pulled'] += pull_f < 1.0

        want = cand[j]
        if self.pos is None:
            self.pos = want  # frame 0: no history to smooth
        else:
            d = (want - self.pos) * CAM_SMOOTH
            m = float(np.linalg.norm(d))
            self.pos = self.pos + (d * (CAM_MAX_STEP / m) if m > CAM_MAX_STEP else d)

        src = carla.Location(*(float(x) for x in self.pos))
        return carla.Transform(src, look_at(src, carla.Location(*(float(x) for x in aim))))

    def choose_along(self, offs, margin):
        """Where along the route the drone sits, relative to the bus (notebook rule)."""
        return min(self.along, min(offs) - margin)

    def summary(self, n_frames):
        along, lat, h = self.flown
        return {
            'mode'           : 'road_corridor_drone',
            'flown'          : {'along_m': round(along, 2), 'lateral_m': round(lat, 2),
                                'height_m': round(h, 2)},
            'applied'        : {'along_m': round(self.along, 2),
                                'lateral_m': round(self.lat, 2),
                                'height_m': round(self.h, 2)},
            'lateral_clamped': abs(lat - self.lat) > 0.05,
            'height_clamped' : abs(h - self.h) > 0.05,
            **{f'{k}_frac': round(v / max(1, n_frames), 3)
               for k, v in self.stats.items()},
        }


def drain():
    """Throw away images buffered by the ticks that spawning does."""
    for q in (rgb_q, seg_q):
        while not q.empty():
            q.get_nowait()


def grab(q, frame, timeout=20.0):
    """The image stamped with exactly this frame."""
    while True:
        img = q.get(timeout=timeout)
        if img.frame == frame:
            return img
        if img.frame > frame:
            raise RuntimeError(f'sensor overran: wanted frame {frame}, got {img.frame}')


def step(drone, bus):
    """Aim, advance one tick, return the RGB and instance-segmentation images for it."""
    tf = drone.pose(bus)
    rgb_cam.set_transform(tf)
    seg_cam.set_transform(tf)
    frame = world.tick()
    return grab(rgb_q, frame), grab(seg_q, frame)


# ---- notebook 03_record_rmot.ipynb, cell 24 ----
def seg_planes(seg_image):
    """`(key, tag)` planes from one instance-segmentation frame."""
    a = np.reshape(np.frombuffer(seg_image.raw_data, dtype=np.uint8),
                   (seg_image.height, seg_image.width, 4))
    key = (a[:, :, 0].astype(np.uint32) << 8) | a[:, :, 1]
    return key, a[:, :, 2]


class KeyVoter:
    """Learns `actor.id -> instance key` from the frames being recorded anyway."""

    def __init__(self):
        self.votes  = {}  # actor id -> {key: pixels voted}
        self.frames = []  # per frame: {key: pixels of that key in the frame}

    def observe(self, key, tag):
        """Call once per frame, before any votes. Returns the vehicle-pixel mask."""
        veh = np.isin(tag, VEHICLE_TAGS)
        k, n = np.unique(key[veh], return_counts=True)
        self.frames.append(dict(zip(k.tolist(), n.tolist())))
        return veh

    def vote(self, actor_id, key, veh, box):
        x1, y1, x2, y2 = box
        m = veh[y1:y2, x1:x2]
        if not m.any():
            return
        k, n = np.unique(key[y1:y2, x1:x2][m], return_counts=True)
        j      = int(n.argmax())
        inside = int(n[j])
        whole  = self.frames[-1].get(int(k[j]), inside)
        if inside < KEY_VOTE_MIN_PX or inside < KEY_VOTE_INSIDE * max(1, whole):
            return  # too occluded to claim anything
        v = self.votes.setdefault(actor_id, {})
        v[int(k[j])] = v.get(int(k[j]), 0) + inside

    def resolve(self):
        """`actor.id -> key`."""
        best, owner = {}, {}
        for a, v in self.votes.items():
            best[a] = max(v.items(), key=lambda kv: kv[1])
        for a, (k, _) in sorted(best.items(), key=lambda kv: -kv[1][1]):
            owner.setdefault(k, a)
        return {a: k for a, (k, _) in best.items() if owner.get(k) == a}

    def pixels(self, frame_i, key):
        return self.frames[frame_i].get(key, 0)


def fill_visibility(annos, voter):
    """Second pass: now that the keys are known, write the exact unoccluded pixel count onto every annotation."""
    keys = voter.resolve()
    for a in annos:
        k = keys.get(a['actor_id'])
        if k is None:
            a['visible_px'], a['visibility'] = -1, None
            continue
        px = voter.pixels(a['image_id'], k)
        w, h = a['bbox_xywh'][2], a['bbox_xywh'][3]
        area = w * h
        a['visible_px'] = int(px)
        a['visibility'] = round(min(1.0, px / area), 4) if area > 0 else 0.0
    return keys


def slot_state(rail, bus, target, confuser, relation):
    """Is the scene still what the prompt describes?."""
    want  = -1.0 if relation == 'behind' else 1.0
    bl    = bus.get_transform().location
    kb    = rail.advance(bl)
    s_bus, _ = rail.near(bl, kb, RAIL_STEP * 2)

    def side(other, sign):
        # Searched only near the bus's own rail index: a vehicle that really is within
        # SLOT_MAX_GAP must project inside that window, and one that is not should fail
        # the slot rather than be matched to some other street.
        ol = other.get_transform().location
        s, lat = rail.near(ol, kb, SLOT_MAX_GAP + 20.0)
        along = s - s_bus
        ok = (along * sign >= SLOT_MIN_CLEAR and abs(lat) <= SLOT_LATERAL
              and abs(along) <= SLOT_MAX_GAP)
        return (bool(ok), round(along, 2), round(abs(lat), 2),
                round(math.hypot(ol.x - bl.x, ol.y - bl.y), 2))

    t_ok, t_along, t_lat, t_gap = side(target, want)
    c_ok, c_along, c_lat, c_gap = side(confuser, -want)
    return {'slot_ok': t_ok, 'confuser_ok': c_ok, 'unambiguous': t_ok and c_ok,
            'gap_m': t_gap, 'along_m': t_along, 'lateral_m': t_lat,
            'conf_gap_m': c_gap, 'conf_along_m': c_along, 'conf_lateral_m': c_lat}


def frame_annotations(image_id, w2c, cam_loc, roles, gt_ids, voter, key, veh):
    """Every annotatable vehicle in this frame, in the Hub schema."""
    out = []
    for a in world.get_actors().filter('*vehicle*'):
        tf = a.get_transform()
        if camera_xyz(tf.location, w2c)[2] <= 0.1:  # behind the camera
            continue
        if tf.location.distance(cam_loc) > MAX_ANNO_DIST:
            continue

        pts = np.array([get_image_point(v, K, w2c)
                        for v in a.bounding_box.get_world_vertices(tf)])
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        cx1, cy1 = max(0.0, x1), max(0.0, y1)
        cx2, cy2 = min(float(WIDTH), x2), min(float(HEIGHT), y2)
        if cx2 - cx1 < MIN_BOX_PX or cy2 - cy1 < MIN_BOX_PX:  # off-screen or a speck
            continue

        role = roles.get(a.id, 'distractor')
        if a.id not in gt_ids:
            gt_ids[a.id] = len(gt_ids)
        voter.vote(a.id, key, veh,
                   (int(cx1), int(cy1), max(int(cx2), int(cx1) + 1),
                    max(int(cy2), int(cy1) + 1)))

        out.append({
            'image_id': image_id,
            'gt_id'   : gt_ids[a.id],
            'actor_id': int(a.id),
            'type_id' : a.type_id,
            'class'   : vehicle_class(a),
            'role'    : role,
            'is_target': role == 'target',
            'color'   : a.attributes.get('color', ''),
            'world_position': {'x': tf.location.x, 'y': tf.location.y,
                               'z': tf.location.z, 'yaw': tf.rotation.yaw},
            'bbox_xyxy': [round(cx1), round(cy1), round(cx2), round(cy2)],
            'bbox_xywh': [round(cx1), round(cy1), round(cx2 - cx1), round(cy2 - cy1)],
            'visible_px': -1,
            'visibility': None,
            'truncated' : bool(x1 < 0 or y1 < 0 or x2 > WIDTH or y2 > HEIGHT),
        })
    return out


def yolo_lines(annos):
    """`class xc yc w h is_target gt_id`, normalised. One file per frame."""
    lines = []
    for a in annos:
        x, y, w, h = a['bbox_xywh']
        lines.append(f'0 {(x + w / 2) / WIDTH:.6f} {(y + h / 2) / HEIGHT:.6f} '
                     f'{w / WIDTH:.6f} {h / HEIGHT:.6f} {int(a["is_target"])} {a["gt_id"]}')
    return '\n'.join(lines)


# ---- notebook 03_record_rmot.ipynb, cell 28 ----
def record_sequence(cfg, scenario, rng):
    """One config x one scenario -> images/, labels/, gt.json. Returns the summary row."""
    cid   = cfg['config_id']
    seq   = f'{cid}_{scenario}'
    spec  = SCENARIOS[scenario]
    base  = os.path.join(OUT_ROOT, seq)
    img_dir, lab_dir = os.path.join(base, 'images'), os.path.join(base, 'labels')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)

    clear_vehicles()
    actors, voter = [], KeyVoter()
    try:
        (convoy, roles, nodes, rail, i0, bus, target, confuser,
         placement) = spawn_convoy(cfg, scenario)
        actors += convoy
        actors += spawn_traffic(nodes, [a.get_transform().location for a in convoy], rng)

        # Read now, while the actors are alive: the meta block below is written after
        # the `finally` has torn them down.
        principals = {'bus': bus.id, 'target': target.id, 'confuser': confuser.id}

        frame = RailFrame(rail)
        # A hand-flown path if one was recorded for this sequence (section 8b),
        # otherwise the procedural road-corridor rail.
        drone = camera_for(cfg, scenario, frame, i0, [bus, target, confuser])
        drain()
        for _ in range(WARMUP_TICKS):
            step(drone, bus)
        drone.reset()   # frame 0 must be the first pose of the shot, not the 80th

        images, annos, gt_ids = [], [], {}
        moving = slot_hits = conf_hits = clean_hits = 0

        for i in range(N_FRAMES):
            rgb, seg = step(drone, bus)
            w2c = np.array(rgb.transform.get_inverse_matrix())
            cam = rgb.transform.location
            key, tag = seg_planes(seg)
            veh = voter.observe(key, tag)

            fa = frame_annotations(i, w2c, cam, roles, gt_ids, voter, key, veh)
            annos += fa
            st = slot_state(frame, bus, target, confuser, spec['relation'])

            v = bus.get_velocity()
            moving     += math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2) > 0.5
            slot_hits  += st['slot_ok']
            conf_hits  += st['confuser_ok']
            clean_hits += st['unambiguous']

            name = f'{i:06d}.png'
            if USE_FAST_SAVE:
                rgb.save_to_disk(os.path.join(img_dir, name))
            else:
                arr = np.reshape(np.copy(rgb.raw_data),
                                 (rgb.height, rgb.width, 4))[:, :, :3][:, :, ::-1]
                Image.fromarray(arr).save(os.path.join(img_dir, name))

            with open(os.path.join(lab_dir, f'{i:06d}.txt'), 'w') as f:
                f.write(yolo_lines(fa))

            # The pose is taken from `image.transform` -- the pose recorded *with* this
            # frame -- so it can never disagree with the pixels.
            tfm = rgb.transform
            images.append({
                'id': i, 'file_name': name, 'width': WIDTH, 'height': HEIGHT,
                'carla_frame': int(rgb.frame),
                'camera': {'x': round(tfm.location.x, 3), 'y': round(tfm.location.y, 3),
                           'z': round(tfm.location.z, 3),
                           'pitch': round(tfm.rotation.pitch, 3),
                           'yaw': round(tfm.rotation.yaw, 3),
                           'roll': round(tfm.rotation.roll, 3), 'fov': float(FOV)},
                **st})
    finally:
        destroy(actors)

    if USE_FAST_SAVE:
        wait_for_files(img_dir, N_FRAMES)

    # Second pass: the actor-to-key mapping is learned from the sequence, so visibility
    # can only be written once the whole sequence has been seen.
    keys    = fill_visibility(annos, voter)
    unkeyed = sorted({a['actor_id'] for a in annos if a['visible_px'] < 0})
    seen    = len({a['image_id'] for a in annos
                   if a['is_target'] and a['visible_px'] >= 30})
    conf_seen = len({a['image_id'] for a in annos
                     if a['role'] == 'confuser' and a['visible_px'] >= 30})
    missing = [r for r, i in principals.items() if i not in keys]

    gt = {
        'meta': {
            'prompt': spec['prompt'],
            'map': carla_map.name,
            'fps': FPS,
            'seed': SEED,
            'traffic_seed': TRAFFIC_SEED,
            'scenario_id': spec['id'],
            'scenario_name': seq,
            'scenario_description': spec['description'],
            'camera_mode': drone.summary(N_FRAMES)['mode'],
            'num_targets': 1,
            'relation': spec['relation'],
            'anchor':   {'role': 'bus',      'gt_id': gt_ids.get(principals['bus'])},
            'target':   {'role': 'target',   'gt_id': gt_ids.get(principals['target'])},
            'confuser': {'role': 'confuser', 'gt_id': gt_ids.get(principals['confuser']),
                         'relation': opposite(spec['relation'])},
            'config_id': cid,
            'n_frames': len(images),
            'moving_frac': round(moving / max(1, N_FRAMES), 3),
            'slot_ok_frac': round(slot_hits / max(1, N_FRAMES), 3),
            'confuser_ok_frac': round(conf_hits / max(1, N_FRAMES), 3),
            'unambiguous_frac': round(clean_hits / max(1, N_FRAMES), 3),
            'target_visible_frac': round(seen / max(1, N_FRAMES), 3),
            'confuser_visible_frac': round(conf_seen / max(1, N_FRAMES), 3),
            'n_unkeyed_actors': len(unkeyed),
            'unkeyed_principals': missing,
            'placement': placement,
            'weather': WEATHER,
            'camera': {**drone.summary(N_FRAMES), 'flown_pose': None,
                       'fov': float(FOV), 'w': WIDTH, 'h': HEIGHT},
        },
        'images': images,
        'annotations': annos,
    }
    with open(os.path.join(base, 'gt.json'), 'w') as f:
        json.dump(gt, f)

    if missing:
        print(f'   !! {seq}: no instance key resolved for {missing} -- '
              'their visible_px is -1 (unmeasured), not 0')

    return {'sequence': seq, 'dir': base.replace('\\', '/'), **
            {k: gt['meta'][k] for k in ('scenario_id', 'prompt', 'relation', 'n_frames',
                                        'moving_frac', 'slot_ok_frac',
                                        'confuser_ok_frac', 'unambiguous_frac',
                                        'target_visible_frac', 'confuser_visible_frac',
                                        'n_unkeyed_actors')},
            'cam_hard_blocked_frac': gt['meta']['camera']['hard_blocked_frac'],
            'cam_lateral_clamped': gt['meta']['camera']['lateral_clamped'],
            'anchor_shift_m': placement['anchor_shift_m'],
            'n_annotations': len(annos), 'n_tracks': len(gt_ids)}


def wait_for_files(d, n, timeout=60.0):
    """save_to_disk hands the write to a C++ thread pool."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if len(os.listdir(d)) >= n:
            return
        time.sleep(0.1)
    print(f'   ! {d}: only {len(os.listdir(d))}/{n} images landed within {timeout}s')


# ---- notebook 03_record_rmot.ipynb, cell 22 (hand-flown paths; used by --viewpoint flown) ----
DRONE_PATHS_FILE = args.paths  # RQ4: from the command line
FLY_DRIFT_TOL    = 3.0    # m the bus may differ on replay before the pose is shifted


def load_paths():
    """A damaged file costs the flown paths, not the notebook."""
    if not os.path.exists(DRONE_PATHS_FILE) or os.path.getsize(DRONE_PATHS_FILE) == 0:
        return {}
    try:
        with open(DRONE_PATHS_FILE) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f'!! {DRONE_PATHS_FILE} is not valid JSON ({e}) -- carrying on with none')
        return {}


DRONE_PATHS = load_paths()


class FlownPath:
    """Replays a hand-flown drone path, so the shot is whatever you composed."""

    def __init__(self, entry):
        self.poses = entry['poses']
        self.track = entry['bus']
        self.i     = 0
        self.drift = 0

    def reset(self):
        """Warm-up ticks call pose() too, and this camera is indexed, not computed."""
        self.i     = 0
        self.drift = 0

    def pose(self, bus, lead=1.0 / FPS):
        p = self.poses[min(self.i, len(self.poses) - 1)]
        t = self.track[min(self.i, len(self.track) - 1)]
        self.i += 1
        bl = bus.get_transform().location
        dx, dy, dz = bl.x - t['x'], bl.y - t['y'], bl.z - t['z']
        # Determinism should make this zero; if it breaks, keep the subject in shot.
        if math.sqrt(dx * dx + dy * dy + dz * dz) > FLY_DRIFT_TOL:
            self.drift += 1
        else:
            dx = dy = dz = 0.0
        return carla.Transform(
            carla.Location(p['x'] + dx, p['y'] + dy, p['z'] + dz),
            carla.Rotation(pitch=p['pitch'], yaw=p['yaw'], roll=p['roll']))

    def summary(self, n_frames):
        return {'mode': 'flown_drone', 'n_poses': len(self.poses),
                'drift_corrected_frac': round(self.drift / max(1, n_frames), 3),
                'hard_blocked_frac': 0.0, 'foliage_frac': 0.0,
                'lifted_frac': 0.0, 'pulled_frac': 0.0,
                'lateral_clamped': False, 'height_clamped': False}


print(f'{len(DRONE_PATHS)} flown path(s) loaded; fly more in 04_fly.ipynb')


# ============================================================================
# RQ4 additions
# ============================================================================
class ViewpointRail(DroneRail):
    """The notebook's road-corridor drone, held at a fixed bearing to the convoy.

    Only the drone's along-route station and lateral offset change; obstacle
    avoidance, line-of-sight checks, smoothing and look-at are DroneRail's.
    """

    def __init__(self, viewpoint, rail, i0, convoy, standoff, height):
        self.viewpoint = viewpoint
        self.along = {'following': -standoff, 'oncoming': standoff, 'side': 0.0}[viewpoint]
        self.lat = standoff if viewpoint == 'side' else 0.0
        self.h = float(np.clip(height, CAM_H_MIN, CAM_H_MAX))
        self.flown = (self.along, self.lat, self.h)
        self.rail = rail
        rail.k = i0
        self.convoy = list(convoy)
        self.P, self.R = rail.P, rail.R
        self.obs = local_obstacles(self.P)
        self.pos = None
        self.stats = {'hard_blocked': 0, 'foliage': 0, 'lifted': 0, 'pulled': 0}

    def choose_along(self, offs, margin):
        if self.viewpoint == 'following':  # behind the rearmost vehicle
            return min(self.along, min(offs) - margin)
        if self.viewpoint == 'oncoming':   # ahead of the frontmost vehicle
            return max(self.along, max(offs) + margin)
        return float(np.mean(offs))         # side: abeam of the convoy's middle

    def summary(self, n_frames):
        s = super().summary(n_frames)
        s['mode'] = f'viewpoint_rail_{self.viewpoint}'
        s['viewpoint'] = self.viewpoint
        return s


def camera_for(cfg, scenario, rail_frame, i0, convoy):  # RQ4: replaces the notebook's
    if args.viewpoint == 'flown':
        entry = DRONE_PATHS.get(f"{cfg['config_id']}_{scenario}")
        if entry is None:
            raise SpawnFailed(f"no hand-flown path for {cfg['config_id']}_{scenario}")
        return FlownPath(entry)
    return ViewpointRail(args.viewpoint, rail_frame, i0, convoy, args.standoff, args.height)


def write_preview(seq_dir, out_path):
    """First / middle / last frame side by side; target green, confuser red, bus blue."""
    gt = json.load(open(os.path.join(seq_dir, 'gt.json')))
    by_img = {}
    for a in gt['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    n = len(gt['images'])
    tiles = []
    for i in sorted({0, n // 2, n - 1}):
        im = Image.open(os.path.join(seq_dir, 'images', gt['images'][i]['file_name'])).convert('RGB')
        d = ImageDraw.Draw(im)
        for a in by_img.get(i, []):
            col = {'target': (32, 192, 32), 'confuser': (224, 32, 32), 'bus': (48, 128, 255)}.get(a['role'])
            if col:
                x, y, w, h = a['bbox_xywh']
                d.rectangle([x, y, x + w, y + h], outline=col, width=4)
        c = gt['images'][i]['camera']
        d.text((20, 20), f"f{i} cam z={c['z']:.0f} pitch={c['pitch']:.0f} yaw={c['yaw']:.0f}"
               + ('' if gt['images'][i]['unambiguous'] else '  AMBIGUOUS'), fill=(255, 255, 0))
        tiles.append(im.resize((960, 540)))
    sheet = Image.new('RGB', (960 * len(tiles), 540))
    for k, t in enumerate(tiles):
        sheet.paste(t, (960 * k, 0))
    sheet.save(out_path, quality=85)


def viewpoint_angles(seq_dir):
    """|camera yaw - bus yaw| per frame, degrees: ~0 following, ~180 oncoming, ~90 side."""
    gt = json.load(open(os.path.join(seq_dir, 'gt.json')))
    bus = {a['image_id']: a['world_position']['yaw'] for a in gt['annotations'] if a['role'] == 'bus'}
    return [abs((im['camera']['yaw'] - bus[im['id']] + 180.0) % 360.0 - 180.0)
            for im in gt['images'] if im['id'] in bus]


def main():
    global OUT_ROOT
    if args.smoke:
        OUT_ROOT = os.path.join(args.out, '_smoke', args.viewpoint)
    if os.path.isdir(OUT_ROOT) and (args.smoke or args.overwrite):
        shutil.rmtree(OUT_ROOT)
    os.makedirs(OUT_ROOT, exist_ok=True)

    wanted = args.configs or [c['config_id'] for c in CONFIGS]
    rng = random.Random(TRAFFIC_SEED)
    rows, skipped = [], []
    t0 = time.time()
    for cid in wanted:
        cfg = CONFIG_BY_ID[cid]
        scenario = cfg['scenario']
        seq_dir = os.path.join(OUT_ROOT, f'{cid}_{scenario}')
        if os.path.exists(os.path.join(seq_dir, 'gt.json')) and not args.overwrite:
            print(f'{cid}_{scenario}: exists, skipping (--overwrite to redo)')
            continue
        try:
            row = record_sequence(cfg, scenario, rng)
        except SpawnFailed as e:
            skipped.append({'config_id': cid, 'scenario': scenario, 'reason': f'spawn failed: {e}'})
            print(f'{cid}_{scenario}: SKIP -- {e}')
            continue
        ang = viewpoint_angles(seq_dir)
        row['viewpoint'] = args.viewpoint
        row['view_angle_median'] = round(float(np.median(ang)), 1) if ang else None
        rows.append(row)
        write_preview(seq_dir, os.path.join(seq_dir, 'preview.jpg'))
        print(f"{row['sequence']:<16} {row['n_frames']:>4} fr  view {row['view_angle_median']}deg  "
              f"unamb {row['unambiguous_frac']:.0%}  vis {row['target_visible_frac']:.0%}/"
              f"{row['confuser_visible_frac']:.0%}  mov {row['moving_frac']:.0%}  "
              f"cam-blocked {row['cam_hard_blocked_frac']:.0%}")

    index_path = os.path.join(OUT_ROOT, 'master_index.json')
    old = json.load(open(index_path)) if os.path.exists(index_path) else {'sequences': [], 'skipped': []}
    done = {r['sequence'] for r in rows}
    index = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'command': ' '.join(sys.argv),
        'map': carla_map.name, 'server_version': client.get_server_version(),
        'seed': SEED, 'traffic_seed': TRAFFIC_SEED, 'fps': FPS,
        'viewpoint': args.viewpoint, 'standoff_m': args.standoff, 'height_m': args.height,
        'sequences': [r for r in old['sequences'] if r['sequence'] not in done] + rows,
        'skipped': skipped,
    }
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2)
    print(f'\ndone -> {index_path}  ({len(rows)} recorded, {len(skipped)} skipped, '
          f'{(time.time() - t0) / 60:.1f} min)')


if __name__ == '__main__':
    try:
        main()
    finally:
        # notebook cell 34: leave the server clean and in async mode
        try:
            for cam in (rgb_cam, seg_cam):
                cam.stop()  # stop the listener threads first, or the client aborts at exit
            for s in list(world.get_actors().filter('sensor.camera.*')):
                s.destroy()
            clear_vehicles()
        finally:
            exit_sync()
            sys.stdout.flush()
            # libcarla's client can abort in its static destructors at interpreter exit
            # ("terminate called without an active exception"); everything is cleaned up
            # and written by now, so skip them.
            os._exit(0)
