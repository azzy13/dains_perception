"""Week 3 deliverable: the query schema, pinned by example.

Each prompt below is paired with its full expected parse. Together with
``query_parser.RELATIONS`` these cases *are* the contract the Week 4
association term is written against — change them only deliberately.

Run:  python -m pytest tests/test_query_parser.py -v
"""

import pytest

from query_parser import (
    DEFAULT_RELATION_WEIGHT,
    RELATION_KINDS,
    REGION_SET,
    RELATIONS,
    Query,
    QueryParseError,
    UnknownRelationError,
    parse,
)


def _rel(name, arity, temporal, weight=DEFAULT_RELATION_WEIGHT):
    return {"name": name, "arity": arity, "temporal": temporal, "weight": weight}


def _spatial(name):
    return _rel(name, "binary", False)


def _motion(name):
    return _rel(name, "unary", False)


def _temporal(name):
    return _rel(name, "binary", True)


# ---------------------------------------------------------------------------
# The prompt table: (prompt, expected Query.to_dict())
# ---------------------------------------------------------------------------

PLAIN_CASES = [
    ("cars",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": None}),

    ("vehicles",
     {"target": {"class": "vehicle", "attrs": {}},
      "anchor": None, "relation": None}),

    ("the truck",
     {"target": {"class": "truck", "attrs": {}},
      "anchor": None, "relation": None}),
]

ATTRIBUTE_CASES = [
    ("red car",
     {"target": {"class": "car", "attrs": {"color": "red"}},
      "anchor": None, "relation": None}),

    ("large white truck",
     {"target": {"class": "truck", "attrs": {"size": "large", "color": "white"}},
      "anchor": None, "relation": None}),

    # "silver" tags as a compound NOUN, not an adjective — still a color.
    ("silver car",
     {"target": {"class": "car", "attrs": {"color": "silver"}},
      "anchor": None, "relation": None}),

    ("the black suv",
     {"target": {"class": "suv", "attrs": {"color": "black"}},
      "anchor": None, "relation": None}),

    ("small blue van",
     {"target": {"class": "van", "attrs": {"size": "small", "color": "blue"}},
      "anchor": None, "relation": None}),

    # Unrecognised descriptive adjectives are kept, not silently dropped.
    ("damaged red car",
     {"target": {"class": "car", "attrs": {"color": "red", "other": ["damaged"]}},
      "anchor": None, "relation": None}),
]

SPATIAL_INSTANT_CASES = [
    ("red car behind the bus",
     {"target": {"class": "car", "attrs": {"color": "red"}},
      "anchor": {"class": "bus", "attrs": {}},
      "relation": _spatial("behind")}),

    ("car in front of the van",
     {"target": {"class": "car", "attrs": {}},
      "anchor": {"class": "van", "attrs": {}},
      "relation": _spatial("in_front_of")}),

    ("the car to the left of the bus",
     {"target": {"class": "car", "attrs": {}},
      "anchor": {"class": "bus", "attrs": {}},
      "relation": _spatial("left_of")}),

    ("the white van on the left of the truck",
     {"target": {"class": "van", "attrs": {"color": "white"}},
      "anchor": {"class": "truck", "attrs": {}},
      "relation": _spatial("left_of")}),

    ("the black suv right of the bus",
     {"target": {"class": "suv", "attrs": {"color": "black"}},
      "anchor": {"class": "bus", "attrs": {}},
      "relation": _spatial("right_of")}),

    ("silver car next to the truck",
     {"target": {"class": "car", "attrs": {"color": "silver"}},
      "anchor": {"class": "truck", "attrs": {}},
      "relation": _spatial("next_to")}),

    ("car beside the truck",
     {"target": {"class": "car", "attrs": {}},
      "anchor": {"class": "truck", "attrs": {}},
      "relation": _spatial("next_to")}),

    ("the pedestrian between the two cars",
     {"target": {"class": "pedestrian", "attrs": {}},
      "anchor": {"class": "car", "attrs": {"count": 2}},
      "relation": _spatial("between")}),
]

MOTION_STATE_CASES = [
    # Unary: relation is non-None but anchor stays None.
    ("moving cars",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("moving")}),

    ("stationary car",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("stationary")}),

    ("parked cars",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("stationary")}),

    ("braking cars",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("braking")}),

    ("turning vehicles",
     {"target": {"class": "vehicle", "attrs": {}},
      "anchor": None, "relation": _motion("turning")}),

    # Refer-KITTI phrasing.
    ("cars coming from the counterdirection",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("counter_direction")}),

    ("cars in the same direction as ours",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("same_direction")}),

    ("cars driving in the same direction",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None, "relation": _motion("same_direction")}),

    ("oncoming vehicles",
     {"target": {"class": "vehicle", "attrs": {}},
      "anchor": None, "relation": _motion("counter_direction")}),
]

TEMPORAL_CASES = [
    ("car following the truck",
     {"target": {"class": "car", "attrs": {}},
      "anchor": {"class": "truck", "attrs": {}},
      "relation": _temporal("following")}),

    ("the truck overtaking the car",
     {"target": {"class": "truck", "attrs": {}},
      "anchor": {"class": "car", "attrs": {}},
      "relation": _temporal("overtaking")}),

    ("car leading the convoy",
     {"target": {"class": "car", "attrs": {}},
      "anchor": {"class": "convoy", "attrs": {}},
      "relation": _temporal("leading")}),

    ("the bus approaching the intersection",
     {"target": {"class": "bus", "attrs": {}},
      "anchor": {"class": "intersection", "attrs": {}},
      "relation": _temporal("approaching")}),

    # Ego anchor: the relation stays binary, but there is no tracked anchor.
    ("cars approaching us",
     {"target": {"class": "car", "attrs": {}},
      "anchor": None,
      "relation": _temporal("approaching")}),
]

ALL_CASES = (PLAIN_CASES + ATTRIBUTE_CASES + SPATIAL_INSTANT_CASES
             + MOTION_STATE_CASES + TEMPORAL_CASES)


@pytest.mark.parametrize("prompt,expected", ALL_CASES, ids=[c[0] for c in ALL_CASES])
def test_expected_parse(prompt, expected):
    assert parse(prompt).to_dict() == expected


# ---------------------------------------------------------------------------
# Unknown relations: raise, never guess
# ---------------------------------------------------------------------------

UNKNOWN_CASES = [
    ("car under the bridge", "under"),          # unmapped preposition
    ("cars honking at the truck", "honk"),      # unmapped verb
    # "in" carries a relation, a colour ("cars in black") or a region ("cars
    # in the left).  Anything else it introduces is still a hard error.
    ("cars in the rain", "in"),
]


@pytest.mark.parametrize("prompt,surface", UNKNOWN_CASES, ids=[c[0] for c in UNKNOWN_CASES])
def test_unknown_relation_raises(prompt, surface):
    with pytest.raises(UnknownRelationError) as exc:
        parse(prompt)
    msg = str(exc.value)
    assert surface in msg
    assert "unknown relation" in msg
    # The message must point at the editable table and the closed vocabulary.
    assert "query_parser.py" in msg


# ---------------------------------------------------------------------------
# Post-modifier colour: "cars in black" is the attribute, not a relation
# ---------------------------------------------------------------------------

POSTMOD_COLOR_CASES = [
    ("cars in black", "car", "black"),
    ("cars in red", "car", "red"),
    ("vehicles in silver", "vehicle", "silver"),
    ("cars in white", "car", "white"),
    ("cars in light color", "car", "light"),
    ("cars in grey", "car", "gray"),          # normalised like the pre-modifier
]


@pytest.mark.parametrize(
    "prompt,cls,color", POSTMOD_COLOR_CASES, ids=[c[0] for c in POSTMOD_COLOR_CASES]
)
def test_postmodifier_color_is_an_attribute(prompt, cls, color):
    q = parse(prompt)
    assert q.target["class"] == cls
    assert q.target["attrs"]["color"] == color
    # It is an attribute, so it must not invent a relation or an anchor.
    assert q.relation is None
    assert q.anchor is None


@pytest.mark.parametrize("color", ["black", "red", "silver", "white"])
def test_postmodifier_color_matches_premodifier(color):
    """"cars in black" and "black cars" state the same thing."""
    assert parse(f"cars in {color}").to_dict() == parse(f"{color} cars").to_dict()


def test_premodifier_colour_wins_over_postmodifier():
    assert parse("red cars in black").target["attrs"]["color"] == "red"


@pytest.mark.parametrize("prompt", ["pedestrian in the pants", "people in the pants"])
def test_non_colour_in_phrase_still_raises(prompt):
    """A garment is not a schema field -- reject rather than silently drop it."""
    with pytest.raises(UnknownRelationError):
        parse(prompt)


# ---------------------------------------------------------------------------
# spaCy mis-tags article-less fragments; the parse must not inherit the damage
# ---------------------------------------------------------------------------

CLASS_PURITY_CASES = [
    # prompt,                    class,     color,   relation
    ("parking cars",             "car",     None,    "stationary"),
    ("parking vehicles",         "vehicle", None,    "stationary"),
    ("standing females",         "female",  None,    "stationary"),
    ("light-color cars",         "car",     "light", None),
    ("light-color vehicles",     "vehicle", "light", None),
    ("black moving vehicles",    "vehicle", "black", "moving"),
    ("red moving vehicles",      "vehicle", "red",   "moving"),
    ("red turning vehicles",     "vehicle", "red",   "turning"),
    ("light-color moving cars",  "car",     "light", "moving"),
]


@pytest.mark.parametrize(
    "prompt,cls,color,rel", CLASS_PURITY_CASES, ids=[c[0] for c in CLASS_PURITY_CASES]
)
def test_modifiers_never_leak_into_the_class(prompt, cls, color, rel):
    """A motion word or an attribute noun is not part of the object class.

    These used to parse to class "parking car" / "color car", which is also
    what went into the detector caption.
    """
    q = parse(prompt)
    assert q.target["class"] == cls
    assert (q.target["attrs"] or {}).get("color") == color
    assert (q.relation or {}).get("name") == rel


MISPARSE_CASES = [
    # "left" is read as the verb *leave*, putting the colour outside the target
    ("left cars in black",      "car",     "black", "left"),
    ("left vehicles in silver", "vehicle", "silver", "left"),
    ("right cars in red",       "car",     "red",   "right"),
]


@pytest.mark.parametrize(
    "prompt,cls,color,region", MISPARSE_CASES, ids=[c[0] for c in MISPARSE_CASES]
)
def test_misparsed_head_does_not_swallow_modifiers(prompt, cls, color, region):
    q = parse(prompt)
    assert q.target["class"] == cls
    assert q.target["attrs"]["color"] == color
    assert q.target["region"] == region


RELCL_CASES = [
    ("cars which are black",           "color",    "black"),
    ("vehicles which are black",       "color",    "black"),
    ("cars which are in light colors", "color",    "light"),
]


@pytest.mark.parametrize(
    "prompt,key,value", RELCL_CASES, ids=[c[0] for c in RELCL_CASES]
)
def test_copular_relative_clause_states_an_attribute(prompt, key, value):
    """"cars which are black" predicates the same colour as "black cars"."""
    assert parse(prompt).target["attrs"][key] == value


RELCL_RELATION_CASES = [
    ("cars which are parking",   "stationary"),
    ("cars which are turning",   "turning"),
    ("cars which are braking",   "braking"),
    ("persons who are walking",  "moving"),
]


@pytest.mark.parametrize(
    "prompt,rel", RELCL_RELATION_CASES, ids=[c[0] for c in RELCL_RELATION_CASES]
)
def test_relative_clause_relations_are_found_whatever_the_pos(prompt, rel):
    assert parse(prompt).relation["name"] == rel


def test_gerund_and_relative_clause_agree():
    """"walking persons" and "persons who are walking" say the same thing."""
    assert parse("walking persons").to_dict() == parse("persons who are walking").to_dict()


UNSUPPORTED_CLAUSES = [
    "cars which are faster than ours",     # ego-relative speed comparison
    "vehicles which are slower than ours",
    "cars which are in the left and turning",
]


@pytest.mark.parametrize("prompt", UNSUPPORTED_CLAUSES)
def test_unsupported_relative_clause_raises_not_drops(prompt):
    """These used to parse to a bare "cars" -- the constraint vanished.

    Silently dropping a constraint turns a hard prompt into an easy one and
    scores the result as a win, which is the failure the guard exists for.
    """
    with pytest.raises(UnknownRelationError):
        parse(prompt)


# ---------------------------------------------------------------------------
# Viewer-relative region: an entity-level field, both word orders
# ---------------------------------------------------------------------------

REGION_CASES = [
    ("left cars",                 "left"),
    ("right vehicles",            "right"),
    ("cars in the left",          "left"),
    ("cars in right",             "right"),
    ("cars in the top left",      "top-left"),
    ("cars in the bottom right",  "bottom-right"),
    ("cars in the upper left",    "top-left"),     # alias -> emitted label
    ("cars which are in the left", "left"),
]


@pytest.mark.parametrize("prompt,region", REGION_CASES, ids=[c[0] for c in REGION_CASES])
def test_region_is_parsed(prompt, region):
    assert parse(prompt).target["region"] == region


@pytest.mark.parametrize("region", ["left", "right"])
def test_region_word_order_agrees(region):
    """"left cars" and "cars in the left" state the same constraint."""
    assert parse(f"{region} cars").to_dict() == parse(f"cars in the {region}").to_dict()


def test_region_combines_with_colour():
    q = parse("red cars in the left")
    assert q.target["attrs"]["color"] == "red"
    assert q.target["region"] == "left"


def test_region_is_absent_when_the_prompt_has_none():
    """The field is omitted, not None -- prompts without a region are
    byte-identical to what the Week-3 contract already pinned."""
    assert "region" not in parse("the red sedan behind the bus").target
    assert "region" not in parse("cars").target


def test_region_vocabulary_matches_the_scene_graph():
    """A parsed region must be comparable to ``node["region"]``."""
    from scene_graph import _SPATIAL_KEYWORDS
    assert set(REGION_SET) == set(_SPATIAL_KEYWORDS)


def test_region_axis_order_follows_the_scene_graph_label():
    """``_region_label`` emits "<vertical>-<horizontal>"; never "left-top"."""
    assert parse("cars in the left top").target["region"] == "top-left"


EGO_HEADING_CASES = [
    ("cars with the counter direction of ours",  "counter_direction"),
    ("vehicles with the same direction of ours", "same_direction"),
    ("cars in the counter direction",            "counter_direction"),
]


@pytest.mark.parametrize(
    "prompt,rel", EGO_HEADING_CASES, ids=[c[0] for c in EGO_HEADING_CASES]
)
def test_preposition_introducing_a_matched_phrase_is_not_an_error(prompt, rel):
    """The relation was found; the "with"/"in" that introduces it is not an
    unknown relation.  These used to match the phrase and then raise on the
    preposition, throwing away a successful parse."""
    q = parse(prompt)
    assert q.relation["name"] == rel
    assert q.notes and "ego-relative" in q.notes[0]


def test_region_survives_an_ego_relative_relation():
    q = parse("left cars in the counter direction of ours")
    assert q.target["region"] == "left"
    assert q.relation["name"] == "counter_direction"


@pytest.mark.parametrize("prompt", [
    "cars in front of the camera",
    "cars in front of ours",
    "vehicles in front of the camera",
])
def test_the_camera_is_the_ego_viewpoint_not_an_anchor_object(prompt):
    """"the camera" and "ours" name the same thing: the ego viewpoint.

    Parsing "the camera" as an anchor of class "camera" claimed an object
    anchor that no detector emits and that no tracker can supply.
    """
    q = parse(prompt)
    assert q.anchor is None
    assert q.relation["name"] == "in_front_of"
    assert q.notes and "ego" in q.notes[0]


def test_empty_prompt_raises():
    with pytest.raises(QueryParseError):
        parse("   ")


def test_unknown_relation_is_a_query_parse_error():
    assert issubclass(UnknownRelationError, QueryParseError)


# ---------------------------------------------------------------------------
# Schema invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prompt", [c[0] for c in ALL_CASES])
def test_target_always_present(prompt):
    q = parse(prompt)
    assert q.target["class"]
    assert isinstance(q.target["attrs"], dict)


@pytest.mark.parametrize("prompt", [c[0] for c in ALL_CASES])
def test_relation_shape_is_exactly_the_contract(prompt):
    """The relation payload carries the four contract keys and nothing else.

    Extra per-relation metadata (kind, ego_relative) lives in RELATIONS, so the
    query itself never drifts from the schema Week 4 codes against.
    """
    q = parse(prompt)
    if q.relation is None:
        return
    assert set(q.relation) == {"name", "arity", "temporal", "weight"}
    assert q.relation["name"] in RELATIONS
    assert q.relation["arity"] in ("unary", "binary")
    assert isinstance(q.relation["temporal"], bool)
    assert isinstance(q.relation["weight"], float)


@pytest.mark.parametrize("prompt", [c[0] for c in ALL_CASES])
def test_unary_relations_never_carry_an_anchor(prompt):
    q = parse(prompt)
    if q.relation is not None and q.relation["arity"] == "unary":
        assert q.anchor is None


@pytest.mark.parametrize("prompt", [c[0] for c in ALL_CASES])
def test_anchor_implies_a_relation(prompt):
    """An anchor is only meaningful as the second argument of a relation."""
    q = parse(prompt)
    if q.anchor is not None:
        assert q.relation is not None
        assert q.relation["arity"] == "binary"


@pytest.mark.parametrize("prompt", [c[0] for c in ALL_CASES])
def test_relation_is_soft_never_a_hard_filter(prompt):
    """A weight is always present, and no key implies filtering or an eval order.

    This is what keeps the association stage from reading the query as
    "find the anchor first, then search near it".
    """
    q = parse(prompt)
    if q.relation is None:
        return
    assert q.relation["weight"] > 0.0
    forbidden = {"filter", "hard", "required", "must", "order", "stage", "first"}
    assert not (forbidden & set(q.relation))
    assert not (forbidden & set(q.to_dict()))


def test_weight_is_overridable():
    q = parse("red car behind the bus", weight=0.35)
    assert q.relation["weight"] == 0.35
    # Overriding the weight changes nothing else about the parse.
    assert q.relation["name"] == "behind"
    assert q.anchor == {"class": "bus", "attrs": {}}


def test_plain_prompts_reduce_to_classic_mot():
    for prompt, _ in PLAIN_CASES + ATTRIBUTE_CASES:
        q = parse(prompt)
        assert q.is_plain
        assert q.anchor is None and q.relation is None
    assert not parse("moving cars").is_plain


# ---------------------------------------------------------------------------
# Relation vocabulary
# ---------------------------------------------------------------------------

def test_vocabulary_is_closed_and_well_formed():
    expected = {
        "spatial_instant": {"behind", "in_front_of", "left_of", "right_of",
                            "next_to", "between"},
        "motion_state": {"moving", "stationary", "braking", "turning",
                         "counter_direction", "same_direction"},
        "temporal": {"following", "approaching", "overtaking", "leading"},
    }
    by_kind = {k: set() for k in RELATION_KINDS}
    for name, spec in RELATIONS.items():
        assert name == spec.name
        assert spec.kind in RELATION_KINDS
        by_kind[spec.kind].add(name)
    assert by_kind == expected


def test_arity_and_temporal_flags_follow_the_kind():
    for spec in RELATIONS.values():
        if spec.kind == "spatial_instant":
            assert spec.arity == "binary" and spec.temporal is False
        elif spec.kind == "motion_state":
            assert spec.arity == "unary" and spec.temporal is False
        else:
            assert spec.arity == "binary" and spec.temporal is True


def test_only_ego_relative_relations_are_flagged_ego_relative():
    ego = {n for n, s in RELATIONS.items() if s.ego_relative}
    assert ego == {"counter_direction", "same_direction"}


# ---------------------------------------------------------------------------
# Ego-relative predicates: parse fine, flagged, never computed
# ---------------------------------------------------------------------------

EGO_PROMPTS = [
    "cars coming from the counterdirection",
    "cars in the same direction as ours",
    "cars driving in the same direction",
    "oncoming vehicles",
    "cars approaching us",
]


@pytest.mark.parametrize("prompt", EGO_PROMPTS)
def test_ego_relative_prompts_are_noted_not_computed(prompt):
    q = parse(prompt)
    assert q.relation is not None
    assert q.notes, "ego-relative parse must carry a schema note"
    note = " ".join(q.notes).lower()
    assert "reference heading" in note
    assert "carla" in note
    # Flagged only — no computed heading/angle leaks into the query.
    assert "heading" not in q.target["attrs"]
    assert q.anchor is None


def test_non_ego_prompts_carry_no_notes():
    for prompt in ["red car behind the bus", "moving cars", "cars",
                   "car following the truck"]:
        assert parse(prompt).notes == []


def test_relation_kind_is_recoverable_from_the_query():
    assert parse("red car behind the bus").relation_kind == "spatial_instant"
    assert parse("moving cars").relation_kind == "motion_state"
    assert parse("car following the truck").relation_kind == "temporal"
    assert parse("cars").relation_kind is None


def test_query_is_the_returned_type():
    assert isinstance(parse("cars"), Query)
