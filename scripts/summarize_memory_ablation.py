#!/usr/bin/env python3
"""Aggregate memory-ablation JSONL into CSV/JSON and mean +/- 95% CI curves."""
from __future__ import annotations
import argparse,csv,json,math,statistics
from pathlib import Path

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--runs-file',type=Path,default=Path('/root/My_Agent/results/memory_ablation/runs/runs.jsonl')); ap.add_argument('--output-dir',type=Path)
 a=ap.parse_args(); out=a.output_dir or a.runs_file.parent; out.mkdir(parents=True,exist_ok=True)
 rows=[json.loads(x) for x in a.runs_file.read_text().splitlines() if x.strip()]
 groups={}
 for r in rows: groups.setdefault((r['split'],int(r['budget'])),[]).append(r)
 fields=['split','budget','n','mean_node_accesses','std_node_accesses','ci95_node_accesses','mean_unique_nodes','mean_model_calls','mean_memory_biases','solved_rate','mean_time_seconds','errors']
 with (out/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  summary=[]
  for (sp,b),xs in sorted(groups.items()):
   vals=[float(x.get('node_accesses') or 0) for x in xs]; n=len(vals); mean=statistics.fmean(vals) if vals else 0; sd=statistics.stdev(vals) if n>1 else 0; ci=1.96*sd/math.sqrt(n) if n>1 else 0
   row={'split':sp,'budget':b,'n':n,'mean_node_accesses':round(mean,6),'std_node_accesses':round(sd,6),'ci95_node_accesses':round(ci,6),
        'mean_unique_nodes':'NA','mean_model_calls':round(statistics.fmean([float(x.get('model_calls') or 0) for x in xs]),6),
        'mean_memory_biases':round(statistics.fmean([float(x.get('memory_biases_applied') or 0) for x in xs]),6),
        'solved_rate':round(sum(bool(x.get('solved')) for x in xs)/n,6) if n else 0,
        'mean_time_seconds':round(statistics.fmean([float(x.get('elapsed_seconds') or 0) for x in xs]),6),
        'errors':sum(bool(x.get('error')) for x in xs)}
   w.writerow(row); summary.append(row)
 (out/'summary.json').write_text(json.dumps({'protocol':'my-agent-memory-ablation-v1','groups':summary},indent=2,ensure_ascii=False))
 try:
  import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
  for split in sorted({r['split'] for r in rows}):
   data=[r for r in summary if r['split']==split]; x=[r['budget'] for r in data]; y=[r['mean_node_accesses'] for r in data]; ci=[r['ci95_node_accesses'] for r in data]
   plt.figure(figsize=(7,4.5)); plt.plot(x,y,marker='o',label='mean expanded-node visits'); plt.fill_between(x,[v-c for v,c in zip(y,ci)],[v+c for v,c in zip(y,ci)],alpha=.2,label='95% CI'); plt.xlabel('preloaded memory experiences'); plt.ylabel('node accesses (candidate queries)'); plt.title(f'Memory ablation: PaRoutes {split}'); plt.grid(alpha=.25); plt.legend(); plt.tight_layout(); plt.savefig(out/f'{split}_node_visits_vs_memory.png',dpi=180); plt.close()
 except Exception as e: print('plot_warning:',e)
 print(json.dumps({'summary_csv':str(out/'summary.csv'),'summary_json':str(out/'summary.json')},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
