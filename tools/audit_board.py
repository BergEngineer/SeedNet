"""Validate generated profile metadata against a captured board CSV and summarize."""
import argparse,csv,json,math,statistics
from pathlib import Path
COLUMNS=('index','model','param_bytes','activation_bytes','tile_array_bytes','route_scalar_bytes','correct','exact','samples','median_ns','min_ns','max_ns','task_stack_before_free','task_stack_after_free')
def audit(csv_path,metadata_path,board_path=None):
    models=json.loads(Path(metadata_path).read_text())['models']
    if not models or len({m['name'] for m in models})!=len(models):raise ValueError('invalid model metadata')
    with Path(csv_path).open(newline='') as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=COLUMNS:raise ValueError('invalid CSV header')
        rows=list(reader)
    if len(rows)!=len(models):raise ValueError('profile count mismatch')
    validated=[]
    for i,(r,m) in enumerate(zip(rows,models)):
        if None in r or any(r[k] is None for k in COLUMNS):raise ValueError(f'row {i}: malformed')
        if r['model']!=m['name'] or int(r['index'])!=i:raise ValueError(f'row {i}: unexpected profile order')
        n={k:int(r[k]) for k in COLUMNS if k!='model'}
        if min(n.values())<0 or not 0<n['min_ns']<=n['median_ns']<=n['max_ns']:raise ValueError(f'row {i}: invalid values')
        if n['samples']!=m['subset_samples'] or n['param_bytes']!=m['params'] or n['samples']!=n['exact'] or not 0<n['samples'] or n['correct']>n['samples']:raise ValueError(f'row {i}: sample, data or parity mismatch')
        if not math.isclose(n['correct']*100/n['samples'],m['subset_accuracy_pct'],rel_tol=0,abs_tol=1e-8):raise ValueError(f'row {i}: subset accuracy mismatch')
        if n['task_stack_after_free']>n['task_stack_before_free']:raise ValueError(f'row {i}: invalid stack watermark')
        dataset,seed,variant=r['model'].split('_',2)
        if dataset!=m['dataset'] or int(seed)!=m['seed']:raise ValueError(f'row {i}: profile metadata mismatch')
        validated.append(dict(n,model=r['model'],dataset=dataset,seed=int(seed),variant=variant,accuracy_pct=m['full_holdout_accuracy_pct']))
    board=None
    if board_path:
        lines=Path(board_path).read_text().splitlines()
        if len(lines)!=2 or not lines[0].startswith('META,') or not lines[1].startswith('SEEDNET_END,'):raise ValueError('missing board metadata or end marker')
        data=lines[0].split(',')[1:]
        if len(data)%2:raise ValueError('malformed META fields')
        board=dict(zip(data[::2],data[1::2]))
        if board.get('chip')!='ESP32-S3' or int(board.get('cpu_mhz',0))!=240:raise ValueError('unexpected board or CPU clock')
        board['end_marker']=int(lines[1].split(',')[1])
    summary={}
    for dataset in sorted({r['dataset'] for r in validated}):
        rr=[r for r in validated if r['dataset']==dataset];base={r['seed']:r for r in rr if r['variant']=='pair'}
        if not base:raise ValueError('missing table reference')
        for variant in sorted({r['variant'] for r in rr}):
            g=[r for r in rr if r['variant']==variant]
            if {r['seed'] for r in g}!=set(base) or len(g)!=len(base):raise ValueError('incomplete seed grid')
            changes=[100*(r['median_ns']/base[r['seed']]['median_ns']-1) for r in g]
            summary.setdefault(dataset,{})[variant]=dict(mean_latency_us=statistics.mean(r['median_ns']/1000 for r in g),
                mean_change_vs_pair_pct=statistics.mean(changes),change_sd_pp=statistics.stdev(changes) if len(changes)>1 else None,
                mean_model_data_bytes=statistics.mean(r['param_bytes'] for r in g),mean_full_host_accuracy_pct=statistics.mean(r['accuracy_pct'] for r in g))
    return dict(profiles=len(validated),exact_sample_comparisons=sum(r['exact'] for r in validated),board=board,summary=summary)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);p.add_argument('metadata',type=Path);p.add_argument('--board',type=Path);p.add_argument('--out',type=Path,default=Path('board_audit.json'));a=p.parse_args()
    result=audit(a.csv,a.metadata,a.board);a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['profiles'],result['exact_sample_comparisons'])
if __name__=='__main__':main()
