#!/usr/bin/env python3
"""
Natural-language query parser for referring multi-object tracking.

Decomposes a tracking prompt ("red car behind the bus") into a structured
``Query`` that the association stage consumes:

    Query
      target:   {class, attrs}          # always present
      anchor:   {class, attrs} | None   # None for plain/unary/ego-relative
      relation: {name, arity, temporal, weight} | None

Design contract with the association stage
------------------------------------------
The anchor and the relation are SOFT constraints.  ``relation.weight`` is a
score multiplier, never a filter, and nothing in this schema encodes an
evaluation order: there is no "resolve the anchor first, then search near it"
structure.  The anchor is a weighted constraint scored against *all* candidate
tracks, exactly like the target's own attributes.

A plain prompt ("cars", "red car") yields ``anchor=None, relation=None``, which
is classic MOT — the association stage should fall through to its default path.

This module classifies; it does not compute.  No geometry, no motion math, no
scene-graph lookups.  Relations that cannot be evaluated against the available
ground truth (ego-relative ones) parse normally and are flagged in
``Query.notes``.

Usage:
    from query_parser import parse, UnknownRelationError

    q = parse("red car behind the bus")
    q.target                 # {'class': 'car', 'attrs': {'color': 'red'}}
    q.anchor                 # {'class': 'bus', 'attrs': {}}
    q.relation               # {'name': 'behind', 'arity': 'binary',
                             #  'temporal': False, 'weight': 1.0}
    q.to_dict()              # plain-JSON form of the whole query

Requires spaCy and the small English model:
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Single-source the color vocabulary from the scene graph so the parser and the
# LAB color classifier can never drift apart.
from scene_graph import _COLOR_KEYWORDS, _SPATIAL_KEYWORDS


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class QueryParseError(ValueError):
    """Base class for all parse failures."""


class UnknownRelationError(QueryParseError):
    """A preposition or verb modifies the target but maps to no canonical relation.

    Raised instead of guessing.  Fix by adding the surface form to
    ``PHRASE_RELATIONS`` / ``VERB_RELATIONS`` / ``MODIFIER_RELATIONS`` below.
    """


# ---------------------------------------------------------------------------
# Relation vocabulary (closed set)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RelationSpec:
    """One entry in the closed relation vocabulary.

    kind:
        'spatial_instant' — evaluable from a single frame's geometry
        'motion_state'    — a property of one track's own trajectory
        'temporal'        — a pairwise comparison across frames

    arity:
        'binary' relations take an anchor; 'unary' relations never do.

    temporal:
        True only for the 'temporal' kind, i.e. relations that need a *pairwise*
        cross-frame comparison.  motion_state relations are False even though
        they are derived from a track's history, because the scene graph already
        maintains that per-node (see ``SceneGraphBuilder._motion_attrs``) — no
        pairwise history is needed.

    ego_relative:
        The relation is defined against the ego vehicle's heading.  Parses fine,
        but cannot be scored without a reference heading (absent from the CARLA
        GT).  Flagged in ``Query.notes``; never computed here.

    scene_graph_hint:
        Where an equivalent signal already lives in the scene graph, for Week 4.
        Documentation only — not part of the query contract.
    """

    name: str
    kind: str
    arity: str
    temporal: bool
    default_weight: float = 1.0
    ego_relative: bool = False
    scene_graph_hint: Optional[str] = None


def _spec(name, kind, arity, temporal, ego_relative=False, hint=None) -> RelationSpec:
    return RelationSpec(
        name=name, kind=kind, arity=arity, temporal=temporal,
        ego_relative=ego_relative, scene_graph_hint=hint,
    )


#: The closed relation vocabulary.  Nothing outside this table may appear in a
#: parsed query.  Keyed by canonical relation name.
RELATIONS: Dict[str, RelationSpec] = {
    # --- spatial_instant (binary, single-frame geometry) -------------------
    "behind":      _spec("behind", "spatial_instant", "binary", False,
                         hint="edge 'behind'"),
    "in_front_of": _spec("in_front_of", "spatial_instant", "binary", False,
                         hint="edge 'in-front-of'"),
    "left_of":     _spec("left_of", "spatial_instant", "binary", False,
                         hint="edge 'left-of'"),
    "right_of":    _spec("right_of", "spatial_instant", "binary", False,
                         hint="edge 'right-of'"),
    "next_to":     _spec("next_to", "spatial_instant", "binary", False,
                         hint="edge 'near'"),
    "between":     _spec("between", "spatial_instant", "binary", False),

    # --- motion_state (unary, one track's own trajectory) ------------------
    "moving":      _spec("moving", "motion_state", "unary", False,
                         hint="node motion == 'moving'"),
    "stationary":  _spec("stationary", "motion_state", "unary", False,
                         hint="node motion == 'stationary'"),
    "braking":     _spec("braking", "motion_state", "unary", False),
    "turning":     _spec("turning", "motion_state", "unary", False),
    "counter_direction": _spec("counter_direction", "motion_state", "unary", False,
                               ego_relative=True),
    "same_direction":    _spec("same_direction", "motion_state", "unary", False,
                               ego_relative=True),

    # --- temporal (binary, pairwise across frames) -------------------------
    "following":   _spec("following", "temporal", "binary", True),
    "approaching": _spec("approaching", "temporal", "binary", True),
    "overtaking":  _spec("overtaking", "temporal", "binary", True),
    "leading":     _spec("leading", "temporal", "binary", True),
}

RELATION_KINDS = ("spatial_instant", "motion_state", "temporal")

#: Default soft weight applied to a relation when the caller does not override it.
DEFAULT_RELATION_WEIGHT = 1.0


# ---------------------------------------------------------------------------
# Surface-form lookup tables — edit these to teach the parser new phrasings
# ---------------------------------------------------------------------------

#: Multi-token phrases, matched against the token sequence.  Longest match wins,
#: and a phrase always beats a verb or modifier match.  Phrase tokens are
#: "consumed": they can never be mistaken for the anchor noun chunk.
PHRASE_RELATIONS: Dict[Tuple[str, ...], str] = {
    # spatial
    ("behind",):                      "behind",
    ("in", "back", "of"):             "behind",
    ("in", "front", "of"):            "in_front_of",
    ("ahead", "of"):                  "in_front_of",
    ("to", "the", "left", "of"):      "left_of",
    ("on", "the", "left", "of"):      "left_of",
    ("left", "of"):                   "left_of",
    ("to", "the", "right", "of"):     "right_of",
    ("on", "the", "right", "of"):     "right_of",
    ("right", "of"):                  "right_of",
    ("next", "to"):                   "next_to",
    ("beside",):                      "next_to",
    ("alongside",):                   "next_to",
    ("between",):                     "between",
    # ego-relative motion
    ("in", "the", "same", "direction"):     "same_direction",
    ("in", "the", "same", "lane"):          "same_direction",
    ("same", "direction"):                  "same_direction",
    ("in", "the", "opposite", "direction"): "counter_direction",
    ("from", "the", "opposite", "direction"): "counter_direction",
    ("from", "the", "counterdirection"):    "counter_direction",
    ("in", "the", "counterdirection"):      "counter_direction",
    ("opposite", "direction"):              "counter_direction",
    ("counter", "direction"):               "counter_direction",
    ("counterdirection",):                  "counter_direction",
    ("oncoming",):                          "counter_direction",
}

#: Verb lemma -> canonical relation, for participles attached to the target
#: ("car *following* the truck", "*braking* cars").
VERB_RELATIONS: Dict[str, str] = {
    "follow":   "following",
    "trail":    "following",
    "approach": "approaching",
    "overtake": "overtaking",
    "pass":     "overtaking",
    "lead":     "leading",
    "brake":    "braking",
    "turn":     "turning",
    "move":     "moving",
    "drive":    "moving",
    "travel":   "moving",
    "come":     "moving",
    "go":       "moving",
    "park":     "stationary",
    "stop":     "stationary",
    "wait":     "stationary",
    "walk":     "moving",
    "run":      "moving",
    "stand":    "stationary",
}

#: Adjective / participle modifier -> canonical relation ("*moving* cars").
MODIFIER_RELATIONS: Dict[str, str] = {
    "moving":     "moving",
    "stationary": "stationary",
    "parked":     "stationary",
    "stopped":    "stationary",
    "still":      "stationary",
    "idle":       "stationary",
    "braking":    "braking",
    "turning":    "turning",
    "oncoming":   "counter_direction",
    # Gerunds spaCy tags as NOUN/compound on article-less fragments
    # ("parking cars"), where neither the verb nor the amod path fires.
    "parking":    "stationary",
    "standing":   "stationary",
    "stopping":   "stationary",
    "waiting":    "stationary",
    "walking":    "moving",
    "running":    "moving",
    "driving":    "moving",
    "following":  "following",
    "leading":    "leading",
    "approaching": "approaching",
    "overtaking": "overtaking",
}

#: Nouns that describe an attribute *category* rather than the object itself.
#: "light-color cars" is a light-coloured car, not a "color car".
_ATTRIBUTE_NOUNS = frozenset({"color", "colour", "colors", "colours"})


# ---------------------------------------------------------------------------
# Attribute vocabulary
# ---------------------------------------------------------------------------

#: Colors recognised in prompts.  Sourced from the scene graph's LAB classifier
#: vocabulary so a parsed color is always comparable to ``node["color"]``.
COLOR_SET = frozenset(_COLOR_KEYWORDS)

#: Viewer-relative image regions.  Sourced from the scene graph's spatial
#: keyword table so a parsed region is always comparable to ``node["region"]``,
#: which ``SceneGraphBuilder._region_label`` emits as "<vertical>-<horizontal>".
REGION_SET = frozenset(_SPATIAL_KEYWORDS)

#: Surface form -> the label ``_region_label`` actually emits.
REGION_ALIASES: Dict[str, str] = {
    "upper": "top",
    "lower": "bottom",
}

#: Which axis each region word constrains, so "top left" joins in the same
#: order ``_region_label`` uses and never produces "left-top".
_REGION_AXIS: Dict[str, str] = {
    "top": "v", "bottom": "v",
    "left": "h", "right": "h", "center": "h",
}


def _canonical_region(words) -> Optional[str]:
    """Join region words into the scene graph's own label format.

    ``["left"] -> "left"``; ``["top", "left"] -> "top-left"``.  A prompt may
    constrain one axis or both; matching a one-axis region against a two-axis
    node label is the consumer's job, not the parser's.
    """
    axes: Dict[str, str] = {}
    for word in words:
        canon = REGION_ALIASES.get(word, word)
        axis = _REGION_AXIS.get(canon)
        if axis is None:
            return None
        axes.setdefault(axis, canon)
    if not axes:
        return None
    return "-".join(axes[a] for a in ("v", "h") if a in axes)


#: Size words normalised onto ``SceneGraphBuilder._size_label`` outputs.
SIZE_ALIASES: Dict[str, str] = {
    "tiny":     "tiny",
    "small":    "small",
    "little":   "small",
    "compact":  "small",
    "medium":   "medium",
    "midsize":  "medium",
    "large":    "large",
    "big":      "large",
    "huge":     "large",
    "giant":    "large",
}

#: Pronouns and nouns that refer to the ego vehicle rather than a tracked object.
EGO_TOKENS = frozenset({
    "us", "we", "our", "ours", "ourselves", "me", "my", "mine", "i",
    "ego", "self",
    # The sensor itself is the ego viewpoint, not a tracked candidate:
    # "cars in front of the camera" says the same thing as "cars in front of
    # ours", and was previously parsed as an anchor on an object of class
    # "camera" that no detector will ever emit.
    "camera", "cam", "viewer", "vehicle_ego",
})

#: Determiners/quantifiers that carry no discriminative signal.
_STOP_MODIFIERS = frozenset({"the", "a", "an", "this", "that", "these", "those",
                             "all", "any", "some", "other", "same"})


# ---------------------------------------------------------------------------
# Query schema
# ---------------------------------------------------------------------------

@dataclass
class Query:
    """Structured form of a tracking prompt.

    ``anchor`` and ``relation`` are soft constraints — see the module docstring.
    ``notes`` carries schema-level caveats (e.g. ego-relative relations that
    need a reference heading) for the association stage to surface or ignore.
    """

    target: Dict[str, Any]
    anchor: Optional[Dict[str, Any]] = None
    relation: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)
    text: str = ""

    @property
    def is_plain(self) -> bool:
        """True when this reduces to classic MOT (no anchor, no relation)."""
        return self.anchor is None and self.relation is None

    @property
    def relation_kind(self) -> Optional[str]:
        """'spatial_instant' | 'motion_state' | 'temporal', or None."""
        if self.relation is None:
            return None
        return RELATIONS[self.relation["name"]].kind

    def to_dict(self) -> Dict[str, Any]:
        """Plain-JSON form.  Key order is presentational, not an eval order."""
        return {
            "target":   self.target,
            "anchor":   self.anchor,
            "relation": self.relation,
        }


def _make_relation(name: str, weight: Optional[float] = None) -> Dict[str, Any]:
    """Build the relation payload.  Exactly the four contract keys.

    Anything else about the relation (kind, ego_relative, scene-graph hint) is
    looked up from ``RELATIONS[name]`` rather than duplicated into the query.
    """
    spec = RELATIONS[name]
    return {
        "name":     spec.name,
        "arity":    spec.arity,
        "temporal": spec.temporal,
        "weight":   float(spec.default_weight if weight is None else weight),
    }


# ---------------------------------------------------------------------------
# spaCy pipeline (lazy singleton)
# ---------------------------------------------------------------------------

_NLP = None
_SPACY_MODEL = "en_core_web_sm"


def _get_nlp():
    global _NLP
    if _NLP is None:
        try:
            import spacy
        except ImportError as exc:  # pragma: no cover - environment issue
            raise QueryParseError(
                "spaCy is required by query_parser. Install with: pip install spacy"
            ) from exc
        try:
            _NLP = spacy.load(_SPACY_MODEL)
        except OSError as exc:  # pragma: no cover - environment issue
            raise QueryParseError(
                f"spaCy model '{_SPACY_MODEL}' is not installed. "
                f"Install with: python -m spacy download {_SPACY_MODEL}"
            ) from exc
    return _NLP


# ---------------------------------------------------------------------------
# Phrase matching
# ---------------------------------------------------------------------------

_MAX_PHRASE_LEN = max(len(p) for p in PHRASE_RELATIONS)


def _match_phrase(doc) -> Optional[Tuple[str, int, int]]:
    """Find the first relation phrase in the token sequence.

    Returns (relation_name, first_token_idx, last_token_idx) or None.
    Longest match wins at each position, so "in front of" beats a bare "in"
    and "to the left of" beats "left of".

    Punctuation is skipped, which makes "counter-direction" match the
    ("counter", "direction") phrase.
    """
    idx = [t.i for t in doc if not t.is_punct]
    words = [doc[i].lower_ for i in idx]

    for start in range(len(words)):
        for length in range(min(_MAX_PHRASE_LEN, len(words) - start), 0, -1):
            name = PHRASE_RELATIONS.get(tuple(words[start:start + length]))
            if name is not None:
                return name, idx[start], idx[start + length - 1]
    return None


# ---------------------------------------------------------------------------
# Noun-chunk -> entity
# ---------------------------------------------------------------------------

def _entity_from_chunk(chunk, skip: frozenset = frozenset()) -> Dict[str, Any]:
    """Build a {class, attrs} entity from a noun chunk.

    class: the chunk root's lemma (so "cars" -> "car"), prefixed by any
           non-color compound noun ("fire truck").
    attrs: color / size / count, plus any remaining descriptive adjectives
           under "other".

    ``skip`` holds token indices already consumed as a relation ("moving" in
    "moving cars", "oncoming" in "oncoming vehicles") so a word can never be
    both the relation and an attribute.
    """
    root = chunk.root
    attrs: Dict[str, Any] = {}
    class_parts: List[str] = []
    other: List[str] = []
    regions: List[str] = []

    for tok in _premodifiers(chunk):
        if tok.i in skip or tok.is_punct:
            continue
        low = tok.lower_

        if low in _STOP_MODIFIERS or tok.dep_ == "det":
            continue

        if tok.dep_ == "nummod":
            try:
                attrs["count"] = int(tok.text)
            except ValueError:
                attrs["count"] = _word_to_int(low, default=tok.text)
            continue

        if low in COLOR_SET:
            attrs["color"] = "gray" if low == "grey" else low
            continue
        if low in SIZE_ALIASES:
            attrs["size"] = SIZE_ALIASES[low]
            continue
        if low in REGION_SET:
            regions.append(low)
            continue

        # "light-color cars": the category noun is not part of the class, and
        # the colour that qualifies it hangs off the noun, not off the head.
        if tok.lemma_.lower() in _ATTRIBUTE_NOUNS or low in _ATTRIBUTE_NOUNS:
            for kid in tok.children:
                if kid.lower_ in COLOR_SET:
                    attrs.setdefault(
                        "color", "gray" if kid.lower_ == "grey" else kid.lower_
                    )
                elif kid.lower_ in SIZE_ALIASES:
                    attrs.setdefault("size", SIZE_ALIASES[kid.lower_])
            continue

        # A relation word left over after one was already claimed ("moving
        # turning vehicles") describes the object; it must never become class.
        if _relation_from_modifier(tok) is not None:
            other.append(low)
            continue

        if tok.dep_ == "compound":
            class_parts.append(low)
            continue
        other.append(low)  # surface form: "damaged", not the lemma "damage"

    if other:
        attrs["other"] = other

    class_parts.append(root.lemma_.lower())
    entity: Dict[str, Any] = {"class": " ".join(class_parts), "attrs": attrs}
    region = _canonical_region(regions)
    if region is not None:
        entity["region"] = region  # omitted entirely when the prompt has none
    return entity


_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _word_to_int(word: str, default):
    return _WORD_NUMBERS.get(word, default)


def _is_ego(chunk) -> bool:
    """True when a chunk refers to the ego vehicle rather than a tracked object."""
    return chunk.root.lower_ in EGO_TOKENS or chunk.root.lemma_.lower() in EGO_TOKENS


# ---------------------------------------------------------------------------
# Relation detection
# ---------------------------------------------------------------------------

def _find_target_chunk(doc, chunks):
    """The chunk headed by the sentence ROOT, else the first chunk.

    The ROOT rule handles "cars coming from the counterdirection" (ROOT=cars).
    The fallback handles "braking cars", where the gerund is ROOT and the only
    noun chunk is its object.
    """
    for chunk in chunks:
        if chunk.root.dep_ == "ROOT":
            return chunk
    return chunks[0]


def _find_verb_relation(doc, target_chunk):
    """Map a participle/verb attached to the target onto a canonical relation.

    Returns (relation_name, verb_token) or None.
    """
    root = target_chunk.root
    candidates = []

    # "car [following] the truck" — acl/relcl/advcl child of the target.
    # POS is not tested: spaCy tags the gerund in "cars which are parking" a
    # NOUN, and a pos_-gated scan let it through with no relation at all.
    for tok in root.children:
        if tok.dep_ in ("acl", "relcl", "advcl"):
            candidates.append(tok)
    # "[braking] cars" — target is the object of a gerund head
    if root.head is not root and root.head.pos_ == "VERB" and root.dep_ in ("dobj", "nsubj"):
        candidates.append(root.head)

    for tok in candidates:
        name = _relation_from_modifier(tok)
        if name is not None:
            return name, tok
    return None


def _misparsed_head(root):
    """The token spaCy made the head of the target, which is really a modifier.

    Refer-KITTI prompts are article-less lowercase fragments, which the parser
    routinely mis-tags: in "left cars in black" it reads "left" as the ROOT verb
    *leave* with "cars" as its object, and hangs "in black" off that verb.  The
    target chunk is then just "cars" and both "left" and "black" fall outside
    every check -- a silent drop, which is worse than a rejection.

    Returns the offending head token, or None when the parse is sane.
    """
    if root.dep_ not in ("dobj", "nsubj"):
        return None
    head = root.head
    if head is root or head.i >= root.i:
        return None
    if head.pos_ not in ("VERB", "NOUN", "ADJ", "AUX"):
        return None
    return head


def _premodifiers(target_chunk):
    """Every token that modifies the target head, however spaCy tagged it.

    Pre-modifier children of the head, plus a ``_misparsed_head`` if there is
    one.  Order is left-to-right so the surface reading is preserved.
    """
    root = target_chunk.root
    # The whole left subtree, not just direct children: in "red moving
    # vehicles" spaCy hangs "red" off "moving" rather than off the head, so a
    # children-only scan loses the colour.
    toks = [t for t in root.subtree if t.i < root.i and not t.is_punct]
    head = _misparsed_head(root)
    if head is not None:
        toks.append(head)
        toks.extend(t for t in head.subtree
                    if t.i < root.i and t is not root and not t.is_punct
                    and t.dep_ != "prep" and root not in list(t.subtree))
    return sorted(set(toks), key=lambda t: t.i)


def _relation_from_modifier(tok) -> Optional[str]:
    """Look a single modifier token up in the relation lexicons, POS-free."""
    return (MODIFIER_RELATIONS.get(tok.lower_)
            or MODIFIER_RELATIONS.get(tok.lemma_.lower())
            or VERB_RELATIONS.get(tok.lemma_.lower()))


def _find_modifier_relation(target_chunk):
    """Map an adjectival/participial pre-modifier onto a relation.

    Returns (relation_name, token) or None.  Handles "moving cars",
    "stationary car", "parked cars", and the gerunds spaCy tags as compound
    nouns ("parking cars"), which the old ``dep_ == "amod"`` test missed --
    those were being absorbed into the class as "parking car" instead.
    """
    for tok in _premodifiers(target_chunk):
        name = _relation_from_modifier(tok)
        if name is not None:
            return name, tok
    return None


_COLOR_NOUNS = frozenset({"color", "colour"})
_RELATIVE_PRONOUNS = frozenset({"which", "that", "who", "whom"})


def _color_from_prep(tok) -> Optional[Tuple[str, set]]:
    """Read a post-modifier ``in <colour>`` as the attribute it plainly is.

    "cars in black" states the same thing as "black cars", which already
    parses; the only difference is that the colour follows the head noun
    instead of preceding it.  Both surface forms fill ``attrs["color"]``, so
    accepting this one adds no field to the Week-3 schema.

    Returns ``(colour, token indices consumed)``, or ``None`` when the phrase
    is anything other than a bare colour -- "pedestrian in the pants" names a
    garment the schema cannot hold, and must still raise rather than be
    silently dropped.
    """
    if tok.lower_ != "in":
        return None

    colour: Optional[str] = None
    consumed = {tok.i}

    for child in tok.children:
        if child.dep_ == "det" or child.is_punct:
            consumed.add(child.i)
            continue
        if child.lower_ in COLOR_SET:            # "cars in black"
            colour = child.lower_
            consumed.add(child.i)
            continue
        if child.lemma_.lower() in _COLOR_NOUNS:  # "cars in light color"
            consumed.add(child.i)
            for grand in child.children:
                if grand.dep_ == "det" or grand.is_punct:
                    consumed.add(grand.i)
                elif grand.lower_ in COLOR_SET:
                    colour = grand.lower_
                    consumed.add(grand.i)
                else:
                    return None
            continue
        return None  # not a colour phrase -- leave it to the caller to reject

    if colour is None:
        return None
    return ("gray" if colour == "grey" else colour), consumed


def _attrs_from_relcl(tok) -> Optional[Tuple[Dict[str, Any], set]]:
    """Read a copular relative clause as the attribute it states.

    "cars which are black" and "cars which are in light colors" predicate a
    colour of the target, exactly as "black cars" does.  spaCy tags the copula
    AUX, so the VERB check below never fired and the colour was silently lost.

    Returns ``(attrs, consumed indices)``, or None when the clause says
    something the schema cannot hold.
    """
    if tok.lemma_.lower() != "be":
        return None

    attrs: Dict[str, Any] = {}
    consumed = {tok.i}
    for child in tok.children:
        if child.dep_ in ("nsubj", "nsubjpass") and child.lower_ in _RELATIVE_PRONOUNS:
            consumed.add(child.i)
            continue
        if child.dep_ == "acomp":                      # "which are black"
            if child.lower_ in COLOR_SET:
                attrs["color"] = "gray" if child.lower_ == "grey" else child.lower_
                consumed.add(child.i)
                continue
            if child.lower_ in SIZE_ALIASES:
                attrs["size"] = SIZE_ALIASES[child.lower_]
                consumed.add(child.i)
                continue
            return None
        if child.dep_ == "prep":                       # "which are in light colors"
            found = _color_from_prep(child)
            if found is not None:
                colour, idxs = found
                attrs["color"] = colour
                consumed.update(idxs)
                continue
            found = _region_from_prep(child)            # "which are in the left"
            if found is not None:
                region, idxs = found
                attrs["region"] = region
                consumed.update(idxs)
                continue
            return None
        return None

    if not attrs:
        return None
    return attrs, consumed


def _region_from_prep(tok) -> Optional[Tuple[str, set]]:
    """Read a post-modifier ``in the left`` as a viewer-relative region.

    The same constraint as the pre-modifier "left cars"; only the word order
    differs.  Returns ``(region, consumed indices)`` or None.
    """
    if tok.lower_ not in ("in", "on", "at", "to"):
        return None

    words: List[str] = []
    consumed = {tok.i}

    def walk(node) -> bool:
        for child in node.children:
            if child.dep_ == "det" or child.is_punct:
                consumed.add(child.i)
                continue
            if child.lower_ in REGION_SET:
                words.append(child.lower_)
                consumed.add(child.i)
                if not walk(child):
                    return False
                continue
            return False
        return True

    if not walk(tok) or not words:
        return None

    # spaCy mis-parses "cars in the top left": it makes "left" the sentence
    # ROOT and leaves only "top" under the preposition.  Pick up region words
    # that continue the phrase in surface order, which the tree has lost.
    doc = tok.doc
    i = max(consumed) + 1
    while i < len(doc):
        nxt = doc[i]
        if nxt.is_punct or nxt.dep_ == "det":
            consumed.add(nxt.i)
            i += 1
            continue
        if nxt.lower_ in REGION_SET:
            words.append(nxt.lower_)
            consumed.add(nxt.i)
            i += 1
            continue
        break

    region = _canonical_region(words)
    if region is None:
        return None
    return region, consumed


def _check_unmapped(doc, target_chunk, consumed: set) -> Dict[str, Any]:
    """Fold post-modifiers we can represent into attributes; raise on the rest.

    Returns the attributes harvested this way (currently only ``color``).
    Raises UnknownRelationError for relational modifiers of the target that
    map to neither the closed relation vocabulary nor an attribute.

    Deliberately narrow: only tokens that modify the *target* are validated.
    A preposition buried inside the anchor phrase ("... the bus at the corner")
    is left alone rather than rejecting an otherwise-good parse.
    """
    root = target_chunk.root
    extra: Dict[str, Any] = {}

    # Prepositions hang off the mis-tagged head in "left cars in black", not
    # off the target, so they must be validated too or the colour is dropped.
    scan = list(root.children)
    misparsed = _misparsed_head(root)
    if misparsed is not None:
        scan.extend(t for t in misparsed.children if t is not root)

    for tok in scan:
        if tok.i in consumed:
            continue
        # A preposition that merely introduces an already-matched relation
        # phrase ("cars *with* the counter direction of ours") is accounted
        # for: the relation was found, so rejecting it here would throw away
        # a successful parse.
        if any(d.i in consumed for d in tok.subtree):
            continue
        if tok.dep_ == "prep" and tok.pos_ == "ADP":
            found = _color_from_prep(tok)
            if found is not None:
                colour, idxs = found
                extra["color"] = colour
                consumed.update(idxs)
                continue
            found = _region_from_prep(tok)
            if found is not None:
                region, idxs = found
                extra["region"] = region
                consumed.update(idxs)
                continue
            raise UnknownRelationError(
                f"unknown relation: preposition '{tok.text}' in "
                f"'{doc.text}' maps to no canonical relation. "
                f"Add it to PHRASE_RELATIONS in query_parser.py, or use one of: "
                f"{', '.join(sorted(RELATIONS))}."
            )
        if tok.dep_ in ("acl", "relcl", "advcl"):
            found = _attrs_from_relcl(tok)
            if found is not None:
                relcl_attrs, idxs = found
                for key, value in relcl_attrs.items():
                    extra.setdefault(key, value)
                consumed.update(idxs)
                continue
        if tok.pos_ in ("VERB", "AUX") and tok.dep_ in ("acl", "relcl", "advcl"):
            raise UnknownRelationError(
                f"unknown relation: verb '{tok.lemma_}' in "
                f"'{doc.text}' maps to no canonical relation. "
                f"Add it to VERB_RELATIONS in query_parser.py, or use one of: "
                f"{', '.join(sorted(RELATIONS))}."
            )

    return extra


def _find_anchor(doc, chunks, target_chunk, after_idx, verb_token):
    """Locate the anchor chunk for a binary relation.

    Two routes, matching the two ways a binary relation surfaces:
      - prepositional: the first noun chunk headed after the relation phrase
      - verbal:        the direct object of the relation verb
    Returns the chunk, or None if nothing suitable follows.
    """
    if verb_token is not None:
        for tok in verb_token.children:
            if tok.dep_ in ("dobj", "pobj", "obj"):
                for chunk in chunks:
                    if chunk.root.i == tok.i:
                        return chunk
                return None

    for chunk in chunks:
        if chunk is target_chunk or chunk.root.i <= after_idx:
            continue
        return chunk
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse(prompt: str, weight: Optional[float] = None) -> Query:
    """Parse a natural-language tracking prompt into a ``Query``.

    Args:
        prompt: e.g. "red car behind the bus", "moving cars", "cars".
        weight: override the relation's soft weight.  ``None`` uses the
                vocabulary default (``DEFAULT_RELATION_WEIGHT``).

    Returns:
        A ``Query``.  Plain prompts yield ``anchor=None, relation=None``.

    Raises:
        QueryParseError:      no noun chunk to use as the target.
        UnknownRelationError: a preposition or verb modifies the target but
                              maps to no canonical relation (never guessed).
    """
    text = (prompt or "").strip()
    if not text:
        raise QueryParseError("empty prompt")

    doc = _get_nlp()(text)
    chunks = list(doc.noun_chunks)
    if not chunks:
        raise QueryParseError(
            f"no noun chunk found in '{text}' — cannot determine a target class"
        )

    target_chunk = _find_target_chunk(doc, chunks)

    # --- relation: phrase > verb > modifier -------------------------------
    relation_name: Optional[str] = None
    verb_token = None
    consumed: set = set()
    phrase_end = -1

    phrase = _match_phrase(doc)
    if phrase is not None:
        relation_name, phrase_start, phrase_end = phrase
        consumed.update(range(phrase_start, phrase_end + 1))
        # The phrase may hang off a verb ("coming from the counterdirection");
        # that verb is subsumed by the more specific phrase reading.
        for tok in target_chunk.root.children:
            if tok.pos_ == "VERB" and any(c.i in consumed for c in tok.subtree):
                consumed.add(tok.i)

    if relation_name is None:
        found = _find_verb_relation(doc, target_chunk)
        if found is not None:
            relation_name, verb_token = found
            consumed.add(verb_token.i)

    if relation_name is None:
        found = _find_modifier_relation(target_chunk)
        if found is not None:
            relation_name, mod_token = found
            consumed.add(mod_token.i)

    # Anything relational left on the target that we could not map is an error,
    # not a guess.
    postmod_attrs = _check_unmapped(doc, target_chunk, consumed)

    target = _entity_from_chunk(target_chunk, skip=frozenset(consumed))
    for key, value in postmod_attrs.items():
        if key == "region":
            target.setdefault("region", value)  # entity-level, not an attr
        else:
            target["attrs"].setdefault(key, value)  # a pre-modifier wins

    if relation_name is None:
        return Query(target=target, anchor=None, relation=None, text=text)

    spec = RELATIONS[relation_name]
    notes: List[str] = []
    anchor: Optional[Dict[str, Any]] = None

    if spec.arity == "binary":
        after = phrase_end if verb_token is None else verb_token.i
        anchor_chunk = _find_anchor(doc, chunks, target_chunk, after, verb_token)
        if anchor_chunk is None:
            raise QueryParseError(
                f"relation '{relation_name}' is binary but no anchor noun phrase "
                f"was found in '{text}'"
            )
        if _is_ego(anchor_chunk):
            # The anchor is the ego vehicle, not a tracked candidate. Same
            # treatment as the ego-relative relations: flag, don't compute.
            anchor = None
            notes.append(
                f"relation '{relation_name}' is anchored on the ego vehicle "
                f"('{anchor_chunk.text}'); scoring it needs an ego reference "
                f"heading, which is not present in the CARLA GT. Flagged, not computed."
            )
        else:
            anchor = _entity_from_chunk(anchor_chunk, skip=frozenset(consumed))

    if spec.ego_relative:
        notes.append(
            f"relation '{relation_name}' is ego-relative; scoring it needs a "
            f"reference heading for the ego vehicle, which is not present in "
            f"the CARLA GT. Flagged, not computed."
        )

    if relation_name == "between":
        notes.append(
            "relation 'between' is declared binary but semantically takes two "
            "anchors; only the single parsed anchor span is emitted."
        )

    return Query(
        target=target,
        anchor=anchor,
        relation=_make_relation(relation_name, weight),
        notes=notes,
        text=text,
    )


def parse_many(prompts, weight: Optional[float] = None):
    """Parse a list of prompts, yielding (prompt, Query | QueryParseError)."""
    for p in prompts:
        try:
            yield p, parse(p, weight=weight)
        except QueryParseError as exc:
            yield p, exc


if __name__ == "__main__":
    import json
    import sys

    demo = sys.argv[1:] or [
        "cars",
        "red car",
        "red car behind the bus",
        "moving cars",
        "car following the truck",
        "cars coming from the counterdirection",
        "cars in the same direction as ours",
    ]
    for prompt, result in parse_many(demo):
        print("=" * 72)
        print(prompt)
        if isinstance(result, QueryParseError):
            print(f"  ERROR: {result}")
            continue
        print("  " + json.dumps(result.to_dict()))
        for note in result.notes:
            print(f"  note: {note}")
