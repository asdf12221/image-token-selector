"""Queue all SpinBench object-region evaluations without evicting GPU processes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.visual_regions import write_json,sha256
from scripts.run_object_region_ablation_v2 import prepare_campaign


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--logs',type=Path,required=True)
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    p.add_argument('--max-workers',type=int,default=1)
    p.add_argument('--gpu-memory-threshold-mib',type=int,default=1000)
    p.add_argument('--indices',type=int,nargs='+')
    args=p.parse_args();indices=args.indices or list(range(2739))
    assert 1<=args.max_workers<=4
    gpus=[int(s) for s in args.gpus.split(',')]
    assert len(set(gpus))==len(gpus)
    args.output.mkdir(parents=True,exist_ok=True);args.logs.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    public=prepare_campaign(args.output,indices,3)
    smoke_indices=[i for i in [4,138,1655] if i in indices] or indices[:3]
    smoke_output=args.output/'smoke'
    smoke_public=prepare_campaign(smoke_output,smoke_indices,3)
    python=str(ROOT/'.venv-vsibench/bin/python')
    config=dict(gpus=gpus,max_workers=args.max_workers,threshold_mib=args.gpu_memory_threshold_mib,
        logs=str(args.logs),controller_sha256=sha256(__file__),
        summarizer_sha256=sha256(ROOT/'scripts/summarize_object_region_ablation_v2.py'),
        smoke_indices=smoke_indices,smoke_minimum_confirmed=min(2,len(smoke_indices)))
    path=args.output/'controller_config.json'
    if path.exists():
        assert json.loads(path.read_text())==config
    else:
        write_json(path,config)
    (args.logs/'.active').touch()
    jobs=[];failures=0
    def completed():
        return sum((args.output/'rows'/f'{r["row_index"]:05d}'/'result.json').exists() for r in public)
    def status(state,**kwargs):
        write_json(args.output/'run_status.json',dict(status=state,controller_pid=os.getpid(),
            updated_at=time.strftime('%F %T'),expected=len(public),completed=completed(),
            jobs=[dict(gpu=g,pid=proc.pid,exit_code=proc.poll(),log=str(log)) for proc,g,log in jobs],**kwargs))
    def stop(signum,frame):
        for proc,_,_ in jobs:
            if proc.poll() is None:
                proc.terminate()
        status('controller_stopped');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    prior_exits=set()
    stage_output=smoke_output
    stage_public=smoke_public
    stage='smoke'
    def stage_completed():
        return sum((stage_output/'rows'/f'{r["row_index"]:05d}'/'result.json').exists() for r in stage_public)
    while True:
        if stage_completed()==len(stage_public) and not any(proc.poll() is None for proc,_,_ in jobs):
            if stage=='full':
                break
            status('validating_smoke',stage=stage)
            with (args.logs/'smoke_validation.log').open('a') as handle:
                validation=subprocess.run([python,str(ROOT/'scripts/summarize_object_region_ablation_v2.py'),
                    str(smoke_output),'--require-complete','--verify-features'],cwd=ROOT,
                    stdout=handle,stderr=subprocess.STDOUT)
            if validation.returncode:
                status('smoke_validation_failed');raise SystemExit(1)
            smoke_summary=json.loads((smoke_output/'summary.json').read_text())
            if smoke_summary['confirmed']<config['smoke_minimum_confirmed']:
                status('localization_validation_failed',smoke_summary=smoke_summary,
                    reason='Too few confirmed localizations; full evaluation has not started')
                raise SystemExit(1)
            for item in smoke_public:
                name=f'{item["row_index"]:05d}'
                destination=args.output/'rows'/name
                if not destination.exists():
                    shutil.copytree(smoke_output/'rows'/name,destination)
            stage='full';stage_output=args.output;stage_public=public
        for proc,_,_ in jobs:
            if proc.poll() is not None and proc.pid not in prior_exits:
                prior_exits.add(proc.pid)
                if proc.returncode:
                    failures+=1
        if failures>=2:
            status('failed',reason='Two worker failures; inspect logs before resuming')
            raise SystemExit(1)
        live=[j for j in jobs if j[0].poll() is None]
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True,timeout=20)
            memory={int(a): (int(b),int(c)) for a,b,c in (line.split(',') for line in raw.splitlines())}
        except (subprocess.SubprocessError,ValueError) as exc:
            status('gpu_query_failed',error=str(exc));time.sleep(10);continue
        # The already queued random-top10 campaign has priority on GPUs 0..3.
        reserved=set()
        prior=ROOT/'results/visual-ig-spinbench-random-top10-20261102/run_status.json'
        if prior.exists():
            prior_status=json.loads(prior.read_text())
            if prior_status.get('status') not in ['complete','failed','validation_failed']:
                reserved.update([0,1,2,3])
        occupied={g for _,g,_ in live}
        if stage_completed()<len(stage_public):
            for gpu in gpus:
                if len(live)>=args.max_workers:
                    break
                if gpu in occupied or gpu in reserved or gpu not in memory:
                    continue
                used,utilization=memory[gpu]
                if used>=args.gpu_memory_threshold_mib or utilization>5:
                    continue
                logfile=args.logs/f'{stage}_gpu{gpu}_{len(jobs):02d}.log'
                cmd=[python,str(ROOT/'scripts/run_object_region_ablation_v2.py'),'--output',str(stage_output),
                     '--device','cuda:0','--threads','4']
                if stage=='smoke' or args.indices:
                    cmd+=['--indices',*[str(r['row_index']) for r in stage_public]]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',
                    TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
                    PYTORCH_ALLOC_CONF='expandable_segments:True')
                with logfile.open('a') as handle:
                    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                        stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                job=(proc,gpu,logfile);jobs.append(job);live.append(job);occupied.add(gpu)
        status('running' if live else 'waiting_for_gpus',gpu_memory_mib={g:v[0] for g,v in memory.items()},
               reserved_for_prior_campaign=sorted(reserved),stage=stage,
               stage_completed=stage_completed(),stage_expected=len(stage_public))
        if stage_completed()<len(stage_public) or live:
            time.sleep(10)
    status('validating')
    log=args.logs/'validation.log'
    with log.open('a') as handle:
        result=subprocess.run([python,str(ROOT/'scripts/summarize_object_region_ablation_v2.py'),
            str(args.output),'--require-complete','--verify-features'],cwd=ROOT,
            stdout=handle,stderr=subprocess.STDOUT)
    status('complete' if result.returncode==0 else 'validation_failed')
    if result.returncode==0:
        overlap=args.output/'ig_overlap'
        with (args.logs/'overlap_validation.log').open('a') as handle:
            audited=subprocess.run([python,str(ROOT/'scripts/analyze_region_ig_overlap.py'),
                '--campaign',str(args.output),'--output',str(overlap)],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
        status('complete' if audited.returncode==0 else 'overlap_validation_failed')
        if audited.returncode:
            raise SystemExit(audited.returncode)
    (args.logs/'.active').unlink(missing_ok=True)
    raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
