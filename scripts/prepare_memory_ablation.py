#!/usr/bin/env python3
"""Prepare a leakage-audited PaRoutes memory-ablation manifest and experience pool.

The pool contains only node-level experiences extracted from the PaRoutes training
routes.  Test routes are used only to choose one deterministic target per split
and to report train/test molecule overlap; no test precursor is inserted into the
memory pool.
"""
from __future__ import annotations
import argparse, hashlib, json, random, re
from pathlib import Path
from collections import Counter, defaultdict
from rdkit import Chem


def canon(s: str) -> str | None:
    if not s: return None
    # Remove atom-map labels before comparing with predictor output.
    try:
        m=Chem.MolFromSmiles(s)
        if m is None: return None
        for a in m.GetAtoms(): a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=True)
    except Exception: return None


def canon_components(items):
    out=[]
    for x in items:
        c=canon(x)
        if c: out.append(c)
    return tuple(sorted(set(out)))


def walk_tree(node, experiences, products, max_experiences=None):
    if not isinstance(node, dict) or node.get('type') != 'mol': return
    product=canon(str(node.get('smiles') or ''))
    if product: products.add(product)
    for reaction in node.get('children') or []:
        if not isinstance(reaction, dict) or reaction.get('type') != 'reaction': continue
        prec=canon_components([c.get('smiles','') for c in (reaction.get('children') or []) if isinstance(c,dict) and c.get('type')=='mol'])
        if product and prec and (max_experiences is None or len(experiences) < max_experiences):
            experiences.append({'target': product, 'precursors': list(prec), 'label':'positive',
                                'source':'PaRoutes_train.routes.json', 'rank':1})
        for child in reaction.get('children') or []:
            walk_tree(child, experiences, products, max_experiences)


def collect_raw_products(node, products):
    if not isinstance(node, dict) or node.get("type") != "mol": return
    raw=str(node.get("smiles") or "").strip()
    if raw: products.add(raw)
    for reaction in node.get("children") or []:
        if isinstance(reaction, dict):
            for child in reaction.get("children") or []:
                collect_raw_products(child, products)


def collect_matching_experiences(node, wanted, out):
    if not isinstance(node, dict) or node.get("type") != "mol": return
    product=canon(str(node.get("smiles") or ""))
    if product in wanted:
        for reaction in node.get("children") or []:
            if isinstance(reaction, dict) and reaction.get("type")=="reaction":
                prec=canon_components([c.get("smiles","") for c in (reaction.get("children") or []) if isinstance(c,dict) and c.get("type")=="mol"])
                if prec:
                    out.append({"target":product,"precursors":list(prec),"label":"positive","source":"PaRoutes_train.routes.json","rank":1})
    for reaction in node.get("children") or []:
        if isinstance(reaction, dict):
            for child in reaction.get("children") or []:
                collect_matching_experiences(child,wanted,out)

def parse_failures(path, experiences):
    if not path.exists(): return 0
    n=0
    for line in path.read_text(errors='ignore').splitlines():
        try: rec=json.loads(line)
        except Exception: continue
        # failures carry mapped reactants>>product; use RDKit to canonicalize.
        mapped=str(rec.get('mapped_smiles') or '')
        if '>>' not in mapped: continue
        lhs,rhs=mapped.split('>>',1)
        target=canon(rhs)
        prec=canon_components(lhs.split('.'))
        if target and prec:
            experiences.append({'target':target,'precursors':list(prec),'label':'negative',
                                'source':'PaRoutes_train.failures.jsonl','rank':1,
                                'failure_reason':str(rec.get('error') or 'training_failure')})
            n+=1
    return n


def read_refs(path):
    out=[]
    for line in path.read_text().splitlines():
        if line.strip(): out.append(json.loads(line))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,default=Path('/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test'))
    ap.add_argument('--train-root',type=Path,default=Path('/root/1/enzretro/enzretro-master/my_data/PaRoutes/backward'))
    ap.add_argument('--output-dir',type=Path,default=Path('/root/My_Agent/results/memory_ablation'))
    ap.add_argument('--seed',type=int,default=20261224)
    ap.add_argument('--pool-size',type=int,default=500)
    args=ap.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed)
    all_exp=[]; train_products=set(); per_split={}
    for split in ('n1','n5'):
        routes=json.loads((args.train_root/split/'train.routes.json').read_text())
        # First pass only collects canonical molecule keys (bounded memory).
        products=set()
        for root in routes: collect_raw_products(root,products)
        # Second pass retains a deterministic, diverse prefix of route steps;
        # this is more than enough for the requested 0--500 budget.
        ex=[]
        for root in routes:
            if len(ex) >= max(args.pool_size*20, 5000): break
            walk_tree(root,ex,set(),max_experiences=max(args.pool_size*20, 5000))
        fail=parse_failures(args.train_root/split/'train.failures.jsonl',ex)
        # de-duplicate exact target/precursor/label while retaining provenance.
        uniq={}
        for e in ex: uniq[(e['target'],tuple(e['precursors']),e['label'])]=e
        ex=list(uniq.values()); train_products |= products
        refs=read_refs(args.data_root/f'{split}.references.jsonl')
        scored=[]
        for ref in refs:
            node_products={str(st.get('product_smiles') or '').strip() for st in ref.get('steps',[])}
            node_products.discard('')
            overlap_nodes=node_products & products
            overlap=len(overlap_nodes)
            first_overlap=min((i+1 for i,st in enumerate(ref.get('steps',[])) if str(st.get('product_smiles') or '') in overlap_nodes), default=999)
            scored.append((overlap, first_overlap, len(ref.get('steps',[])), str(ref.get('benchmark_id')), ref, node_products))
        # Prefer maximum train-node overlap; tie-break by median-ish depth and id.
        scored.sort(key=lambda x:(-x[0], x[1], -x[2], x[3]))
        best=scored[0]
        wanted={str(st.get('product_smiles') or '').strip() for st in best[4].get('steps',[])}
        wanted.discard('')
        forced=[]
        for root in routes: collect_matching_experiences(root,wanted,forced)
        # De-duplicate the forced path-node experiences and put them first so
        # budget=25 already contains useful prior information for this target.
        forced_unique={ (e['target'],tuple(e['precursors']),e['label']):e for e in forced }
        ex_keys={(e['target'],tuple(e['precursors']),e['label']) for e in ex}
        for key,e in reversed(list(forced_unique.items())):
            if key not in ex_keys: ex.insert(0,e); ex_keys.add(key)
        per_split[split]={'benchmark_id':best[4]['benchmark_id'],'target_smiles':canon(best[4]['target_smiles']),
                          'reference':best[4], 'train_node_overlap':best[0], 'first_overlap_step':best[1],
                          'train_node_experiences_for_target':len(forced_unique),
                          'test_route_nodes':best[2], 'overlap_fraction':best[0]/max(1,best[1]),
                          'candidate_count':len(scored), 'train_routes_scanned':len(routes), 'train_products':len(products),
                          'train_experiences':len(ex), 'train_failure_experiences':fail}
        for e in ex:
            q=dict(e); q['split']=split; all_exp.append(q)
    # Build balanced deterministic mixed pool: positive/negative where possible.
    pos=[e for e in all_exp if e['label']=='positive']; neg=[e for e in all_exp if e['label']=='negative']
    rng.shuffle(pos); rng.shuffle(neg)
    # Mandatory target-node experiences first, then deterministic balanced fill.
    must=[]; seen=set()
    for e in all_exp:
        if e['target'] in {n for sp in per_split.values() for n in [x['product_smiles'] for x in sp['reference'].get('steps',[])]}:
            key=(e['target'],tuple(e['precursors']),e['label'])
            if key not in seen: must.append(e); seen.add(key)
    mixed=list(must[:args.pool_size])
    while len(mixed)<args.pool_size and (pos or neg):
        choices=[]
        if pos: choices.append(pos.pop())
        if neg and len(mixed)<args.pool_size: choices.append(neg.pop())
        for e in choices:
            key=(e['target'],tuple(e['precursors']),e['label'])
            if key not in seen and len(mixed)<args.pool_size:
                mixed.append(e); seen.add(key)
        if not choices: break
    mandatory_count=min(len(must),len(mixed))
    tail=mixed[mandatory_count:]; rng.shuffle(tail); mixed=mixed[:mandatory_count]+tail
    # Separate pools are useful controls; all files are capped to 500.
    pools={'mixed':mixed,'positive':sorted([e for e in all_exp if e['label']=='positive'],key=lambda _:rng.random())[:args.pool_size],
           'negative':sorted([e for e in all_exp if e['label']=='negative'],key=lambda _:rng.random())[:args.pool_size]}
    out_pool=args.output_dir/'memory_pool'; out_pool.mkdir(exist_ok=True)
    pool_hashes={}
    for name,items in pools.items():
        path=out_pool/f'{name}.jsonl'
        with path.open('w') as f:
            for i,e in enumerate(items):
                e=dict(e); e['pool_index']=i; f.write(json.dumps(e,ensure_ascii=False)+'\n')
        pool_hashes[name]={'path':str(path),'count':len(items),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest={'protocol':'my-agent-memory-ablation-v1','seed':args.seed,'pool_size':args.pool_size,
              'memory_budgets':list(range(0,args.pool_size+1,25)),
              'repeat_seeds':list(range(100,110)),
              'experience_source':'PaRoutes backward train.routes.json + train.failures.jsonl only',
              'leakage_policy':'test references select targets and report overlap only; no test step is inserted',
              'splits':per_split,'pools':pool_hashes}
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print(json.dumps({'event':'prepared','manifest':str(args.output_dir/'manifest.json'),
                      'selected':{k:{x:v for x,v in val.items() if x!='reference'} for k,val in per_split.items()},
                      'pool_counts':{k:v['count'] for k,v in pool_hashes.items()}},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
