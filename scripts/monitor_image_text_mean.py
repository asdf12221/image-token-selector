"""Monitor image+text mean experiment, preserving honest worker and completion status."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/image-text-mean-spinbench-20261111'
PCTS=(0,10,25,50,75,100)

def alive(pid):
    try:
        text=Path(f'/proc/{pid}/stat').read_text()
        return text.rsplit(')',1)[1].strip().split()[0] != 'Z'
    except (FileNotFoundError,ProcessLookupError): return False

def read(path):
    if not path.exists(): return []
    data=[]
    for line in path.read_text().splitlines():
        try: data.append(json.loads(line))
        except json.JSONDecodeError: break
    return data

def atomic(path,obj):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n'); temp.replace(path)

def main():
    cfg=json.loads((OUT/'launch.json').read_text())
    while True:
        groups={p:[] for p in PCTS}; workers=[]
        for w in cfg['workers']:
            folder=OUT/f"gpu{w['gpu']}"; counts={}
            for p in PCTS:
                rows=read(folder/f'percent_{p:03d}.jsonl'); counts[str(p)]=len(rows); groups[p].extend(rows)
            log=(folder/'worker.log').read_text(errors='replace')[-3000:] if (folder/'worker.log').exists() else ''
            workers.append(dict(**w,alive=alive(w['pid']),counts=counts,log_tail=log[-700:]))
        complete=all(len(groups[p])==2739 and len({r['row_index'] for r in groups[p]})==2739 for p in PCTS)
        healthy=all(w['alive'] or all(n == w['end']-w['start'] for n in w['counts'].values()) for w in workers)
        status='complete' if complete else ('running' if healthy else 'failed')
        metrics={}
        base={r['row_index']:bool(r['score']['correct']) for r in groups[0]}
        for p,rows in groups.items():
            correct=sum(bool(r['score']['correct']) for r in rows)
            paired=[(base[r['row_index']],bool(r['score']['correct'])) for r in rows if r['row_index'] in base]
            metrics[str(p)]=dict(count=len(rows),correct=correct,accuracy=correct/len(rows) if rows else None,paired=len(paired),gained=sum(not a and b for a,b in paired),lost=sum(a and not b for a,b in paired))
        atomic(OUT/'monitor_status.json',dict(status=status,updated_at=time.strftime('%F %T'),workers=workers,metrics=metrics))
        if status != 'running': return
        time.sleep(60)

if __name__=='__main__':
    if '--detach' in sys.argv:
        with (OUT/'monitor.log').open('a') as log:
            p=subprocess.Popen([sys.executable,__file__],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'monitor_pid={p.pid}')
    else: main()
