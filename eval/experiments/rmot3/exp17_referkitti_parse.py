"""Experiment 17: how much of Refer-KITTI can the Week-3 parser actually ground?

Grounding only does something when a prompt names an ANCHOR object and a
relation to it ("the red sedan behind the bus").  Refer-KITTI expressions are
largely attribute + viewer-relative position ("black cars in the left"), which
have no anchor object at all -- for those the grounded path reduces to the plain
one.  This counts which is which before any of it is wired up.
"""
import glob, json, os, sys, collections
R='/isis/home/hasana3/vlmtest/GroundingDINO'; sys.path.insert(0,f'{R}/eval')
import query_parser as qp

files=sorted(glob.glob(f'{R}/dataset/referkitti/expression/*/*.json'))
stat=collections.Counter(); rels=collections.Counter(); fails=collections.Counter()
examples=collections.defaultdict(list)
sentences=set()
for p in files:
    try: sent=json.load(open(p)).get('sentence') or os.path.basename(p)[:-5].replace('-',' ')
    except Exception: continue
    sentences.add(sent.strip().lower())

for sent in sorted(sentences):
    try:
        q=qp.parse(sent)
    except Exception as e:
        stat['parse_error']+=1; fails[type(e).__name__]+=1
        if len(examples['parse_error'])<5: examples['parse_error'].append(f"{sent}  [{type(e).__name__}]")
        continue
    anchor=(q.anchor or {}).get('class')
    rel=(q.relation or {}).get('name')
    if rel is None:
        stat['no_relation']+=1
        if len(examples['no_relation'])<5: examples['no_relation'].append(sent)
    elif anchor is None:
        stat['relation_no_anchor']+=1; rels[rel]+=1
        if len(examples['relation_no_anchor'])<5: examples['relation_no_anchor'].append(f"{sent}  -> {rel}")
    else:
        stat['grounded_binary']+=1; rels[rel]+=1
        if len(examples['grounded_binary'])<5: examples['grounded_binary'].append(f"{sent}  -> {rel} / {anchor}")

tot=sum(stat.values())
print(f"unique Refer-KITTI expressions: {tot}\n")
for k in ('grounded_binary','relation_no_anchor','no_relation','parse_error'):
    print(f"  {k:20} {stat[k]:5d}  ({stat[k]/tot*100:5.1f}%)")
print(f"\nrelations seen: {dict(rels)}")
if fails: print(f"parse error kinds: {dict(fails)}")
for k in ('grounded_binary','relation_no_anchor','no_relation','parse_error'):
    if examples[k]:
        print(f"\n  -- {k} --")
        for e in examples[k]: print(f"     {e}")
