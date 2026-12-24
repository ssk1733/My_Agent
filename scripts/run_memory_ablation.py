#!/usr/bin/env python3
"""Run the fixed-target PaRoutes memory ablation for My_Agent.

This is an open MCTS*/AND-OR search experiment.  The only changing factor is
preloaded RouteSearchHistory experiences (0..500); rule-based local repair and all
other components remain fixed: GraphFP/DMPNNFP-compatible predictor ensemble,
GSETRetro sequence predictor, Top-1-safe fusion, local database, and validation.
"""
from __future__ import annotations
import argparse, json, math, os, random, shutil, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
# Match benchmark import precedence for backbone packages.
for pkg in sorted((ROOT/'models'/'backbones').iterdir(), reverse=True):
    if pkg.is_dir() and str(pkg) not in sys.path: sys.path.insert(0,str(pkg))

import torch, yaml
from rdkit import Chem, RDLogger
from route_planner.runtime.component_factory import (
    select_predictor_configs, resolve_predictor_paths, build_predictor_ensemble,
    build_route_search,
)
from route_planner.planning_tools.search_history import RouteSearchHistory
from route_planner.planning_tools.history_records import HistoryPrecursor, ReactionCandidate
from route_planner.planning_tools.search_session import RouteSearchSession
from route_planner.planner_api import dirpath
from route_planner.runtime import smiles_to_fingerprint
from value_function.value_mlp import MaxDepthValueMLP

MODEL_NAME='graph_template_models.uspto_full'
SEQ_NAME='structure_sequence_models.biochemical_precursors'
DEFAULT_ROOT=ROOT/'results'/'memory_ablation'
DEFAULT_DB=ROOT/'data'/'runtime'/'enzyme_retro.db'


def canon(s):
    m=Chem.MolFromSmiles(str(s or ''))
    if m is None: raise ValueError('invalid SMILES: '+str(s))
    for a in m.GetAtoms(): a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)


def load_stock(path):
    return {canon(x.strip()) for x in path.read_text().splitlines() if x.strip()}


def make_value_fn(config, device):
    model=MaxDepthValueMLP(n_layers=config['n_layers'],fp_dim=config['fp_dim'],
        latent_dim=config['depth_value_latent_dim'],output_dim=config['depth_output_dim'],dropout_rate=0.4).to(device)
    path=Path(dirpath)/config['value_fn_save_folder']/config['value_model']
    model.load_state_dict(torch.load(path,map_location=device)); model.eval()
    def value_fn(smiles):
        fp=smiles_to_fingerprint(smiles,fp_dim=config['fp_dim']).reshape(1,-1)
        with torch.no_grad(): pred=model(torch.as_tensor(fp,dtype=torch.float32,device=device))
        return float(pred.argmax(dim=1).item()+1)
    return value_fn


def insert_experiences(path, rows):
    hist=RouteSearchHistory(str(path))
    for i,e in enumerate(rows):
        target=canon(e['target'])
        prec=tuple(sorted(canon(x) for x in e.get('precursors',[]) if x))
        if not prec: continue
        hid=hist.begin_search(target_key=target,target_query=target,building_blocks=(),
            algorithm='memory_ablation_preload',config_before={},adjustment={})
        cand=ReactionCandidate(target=HistoryPrecursor(target),precursors=tuple(HistoryPrecursor(x) for x in prec),
            step_score=1.0 if e.get('label')=='positive' else 0.1,step_cost=0.0,
            source='PRELOADED_'+str(e.get('label','unknown')).upper(),template=None)
        hist.record_candidates(target_key=target,candidates=[cand],requested_top_k=1,
            model='PaRoutes_training_experience',search_id=hid,context={'pool_index':e.get('pool_index'), 'label':e.get('label')})
        ok=e.get('label')=='positive'
        summary={'ok':ok,'routes':[{'steps':[{'target':{'key':target},'precursors':[{'key':x} for x in prec],
            'template':None,'provenance':'PRELOADED','score':cand.step_score}]}] if ok else [],
            'stats':{'elapsed_seconds':0.0}}
        hist.finish_search(hid,summary)
    hist.close()


def build_model(config, args, device):
    names=[MODEL_NAME,SEQ_NAME]
    seq=config['one_step_model_configs']['structure_sequence_models']['biochemical_precursors']
    seq['gpu']=args.gpu; seq['augmentation']=args.sequence_augmentation
    seq['beam_size']=max(args.sequence_beam_size,args.sequence_max_top_k,args.expansion_topk)
    seq['max_top_k']=max(args.sequence_max_top_k,args.expansion_topk)
    seq['request_timeout']=args.sequence_request_timeout
    selected,_,types=select_predictor_configs(names,config['one_step_model_configs'])
    selected=resolve_predictor_paths(types,selected)
    model=build_predictor_ensemble(one_step_model_types=types,model_configs=selected,
        expansion_topk=max(args.expansion_topk,args.sequence_max_top_k),device=device,
        use_filter=False,filter_path=None,keep_score=True,
        weights=[float(x.get('weight',1.0)) for x in selected],fusion_enabled=True,
        fusion_beam_width=max(args.fusion_beam_width,args.expansion_topk),fusion_consensus_bonus=0.05,
        fusion_method=args.fusion_method,fusion_top1_safe=True,fusion_anchor_model=MODEL_NAME,
        fusion_top1_tie_epsilon=args.top1_safe_tie_epsilon)
    return model


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',type=Path,default=DEFAULT_ROOT/'manifest.json')
    ap.add_argument('--output-dir',type=Path,default=DEFAULT_ROOT/'runs')
    ap.add_argument('--pool',choices=('mixed','positive','negative'),default='mixed')
    ap.add_argument('--budgets',type=str,default='0:500:25')
    ap.add_argument('--repeats',type=int,default=10)
    ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--iterations',type=int,default=10); ap.add_argument('--max-depth',type=int,default=10)
    ap.add_argument('--expansion-topk',type=int,default=20)
    ap.add_argument('--database-path',type=Path,default=DEFAULT_DB); ap.add_argument('--database-top-k',type=int,default=20)
    ap.add_argument('--candidate-beam-width',type=int,default=50)
    ap.add_argument('--repair-max-top-k',type=int,default=50)
    ap.add_argument('--repair-max-attempts',type=int,default=1)
    ap.add_argument('--repair-max-total',type=int,default=10)
    ap.add_argument('--max-candidate-queries',type=int,default=100)
    ap.add_argument('--seed-base',type=int,default=100)
    ap.add_argument('--sequence-augmentation',type=int,default=1); ap.add_argument('--sequence-beam-size',type=int,default=50)
    ap.add_argument('--sequence-max-top-k',type=int,default=50); ap.add_argument('--sequence-request-timeout',type=int,default=600)
    ap.add_argument('--fusion-beam-width',type=int,default=50); ap.add_argument('--fusion-method',choices=('noisy_or','reciprocal_rank'),default='noisy_or')
    ap.add_argument('--top1-safe-tie-epsilon',type=float,default=1e-6)
    ap.add_argument('--fresh',action='store_true')
    args=ap.parse_args(); RDLogger.DisableLog('rdApp.*')
    if args.fresh and args.output_dir.exists(): shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(args.manifest.read_text()); pool_path=Path(manifest['pools'][args.pool]['path'])
    pool=[json.loads(x) for x in pool_path.read_text().splitlines() if x.strip()]
    parts=args.budgets.split(':');
    if len(parts)==3: budgets=list(range(int(parts[0]),int(parts[1])+1,int(parts[2])))
    else: budgets=[int(x) for x in args.budgets.split(',') if x.strip()]
    if not budgets or min(budgets)<0 or max(budgets)>len(pool): raise ValueError('invalid budgets')
    config=yaml.safe_load((ROOT/'configs/planner/route_planning.yaml').read_text())
    device=torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(json.dumps({'event':'load_model','device':str(device),'predictors':[MODEL_NAME,SEQ_NAME]},ensure_ascii=False),flush=True)
    model_started=time.time(); model=build_model(config,args,device); value_fn=make_value_fn(config,device)
    print(json.dumps({'event':'model_loaded','seconds':time.time()-model_started},ensure_ascii=False),flush=True)
    out_json=args.output_dir/'runs.jsonl'
    completed=set()
    if out_json.exists():
        for line in out_json.read_text().splitlines():
            try:
                r=json.loads(line); completed.add((r['split'],r['budget'],r['repeat']))
            except Exception: pass
    for split in ('n1','n5'):
        meta=manifest['splits'][split]; target=canon(meta['target_smiles'])
        stock_path=Path('/root/1/enzretro/enzretro-master/my_data/PaRoutes_multistep_test')/f'{split}-official-stock.txt'
        stock=load_stock(stock_path)
        for budget in budgets:
            for repeat in range(args.repeats):
                seed=args.seed_base+repeat; key=(split,budget,repeat)
                if key in completed: continue
                run_dir=args.output_dir/'memory_dbs'/split/f'b{budget:03d}'
                run_dir.mkdir(parents=True,exist_ok=True)
                db_path=run_dir/f'r{repeat:02d}.sqlite'
                if db_path.exists(): db_path.unlink()
                if budget>0: insert_experiences(db_path,pool[:budget])
                started=time.time(); error=None; solved=False; msg=None; metadata={}
                try:
                    plan=build_route_search(one_step=model,starting_mols=stock,expansion_topk=args.expansion_topk,
                        value_fn=value_fn,iterations=args.iterations,max_depth=args.max_depth,exclude_target=True,
                        search_strategy='MCTS_STAR',keep_search=False,memory_enabled=budget>0,memory_path=str(db_path),
                        memory_online_enabled=True,local_repair_enabled=True,local_repair_mode='rule',
                        local_repair_max_top_k=args.repair_max_top_k,
                        local_repair_max_attempts_per_node=args.repair_max_attempts,
                        local_repair_max_total_repairs=args.repair_max_total,
                        database_enabled=True,
                        database_path=str(args.database_path),database_top_k=args.database_top_k,
                        hybrid_candidate_beam_width=args.candidate_beam_width,source_aware_selection=True,
                        mcts_random_seed=seed,max_candidate_queries=args.max_candidate_queries,
                        candidate_validation_mode='basic')
                    solved,msg=plan(target,0); metadata=dict(getattr(plan,'last_metadata',{}))
                except Exception as exc:
                    error=f'{type(exc).__name__}: {exc}'
                route_len=None
                if solved and msg and msg[0] is not None: route_len=int(msg[0].length)
                rec={'protocol':'my-agent-memory-ablation-v1','split':split,'benchmark_id':meta['benchmark_id'],
                    'target':target,'budget':budget,'repeat':repeat,'seed':seed,'pool':args.pool,
                    'solved':bool(solved),'route_length':route_len,'elapsed_seconds':time.time()-started,
                    'node_accesses':int(metadata.get('candidate_queries',0)),
                    'unique_nodes':None,'model_calls':int(metadata.get('model_calls',0)),
                    'memory_biases_applied':int(metadata.get('memory',{}).get('candidate_biases_applied',0)),
                    'memory_prediction_writes':int(metadata.get('memory',{}).get('prediction_writes',0)),
                    'local_repair_events':len(metadata.get('local_repair',{}).get('events',[])),
                    'error':error,'enhancements':metadata,'memory_db':str(db_path)}
                with out_json.open('a') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
                print(json.dumps({'event':'case_done','split':split,'budget':budget,'repeat':repeat,
                    'node_accesses':rec['node_accesses'],'solved':rec['solved'],'error':error},ensure_ascii=False),flush=True)
    # compact run metadata for exact reproduction
    run_args=vars(args).copy(); run_args['manifest']=str(args.manifest)
    (args.output_dir/'run_config.json').write_text(json.dumps({'args':run_args,'device':str(device),
        'predictors':[MODEL_NAME,SEQ_NAME],'database':str(args.database_path),'fixed_components':
        {'mcts_star':True,'and_or_tree':True,'top1_safe_fusion':True,'database':True,'candidate_validation':'basic','local_repair':'rule','repair_max_top_k':args.repair_max_top_k,'online_memory_per_run':True}},indent=2,default=str))
    print(json.dumps({'event':'complete','runs_file':str(out_json)},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
