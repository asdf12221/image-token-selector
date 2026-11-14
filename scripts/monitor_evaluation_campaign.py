"""Persistent monitor for the authorized evaluation campaign and model download.

Restarts an exited scheduler or downloader, preserves worker checkpoints, and
records alerts for slow progress and unresolved scores. Never kills eval workers.
"""
import argparse
import atexit
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.protocols import BUDGETS


def read(path,default=None):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return default


def write(path,value):
    tmp=path.with_name(path.name+'.monitor.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def matching_process(pid,script):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]
        return stat!='Z' and str(ROOT/script).encode() in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (OSError,IndexError,TypeError):return False


def launch(command,log,tmp):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        p=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,TMPDIR=str(tmp),HF_ENDPOINT='https://hf-mirror.com'),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return p.pid


def work_remaining(campaign):
    state=read(campaign/'campaign_status.json',{})
    download=read(ROOT/'models/Qwen2.5-VL-7B-Instruct/download_status.json',{})
    return bool(state.get('active') or state.get('queued') or state.get('status')=='running' or download.get('status')!='complete')


def snapshot(args,memory):
    now=time.time();alerts=[];actions=[]
    campaign=args.campaign;state=read(campaign/'campaign_status.json',{})
    controller=state.get('supervisor_pid')
    scheduler_live=matching_process(controller,'scripts/supervise_official_evaluations.py')
    if state.get('active') or state.get('queued'):
        if not scheduler_live:
            history=[t for t in memory.get('scheduler_restarts',[]) if now-t<3600]
            if len(history)<3:
                tmp=Path(state['tmp']);tmp.mkdir(parents=True,exist_ok=True);(tmp/'.active').touch()
                command=[str(ROOT/'.venv-vsibench/bin/python'),'-u',str(ROOT/'scripts/supervise_official_evaluations.py'),'--output',str(campaign),'--tmp',str(tmp)]
                pid=launch(command,tmp/'logs/supervisor.log',tmp);history.append(now)
                actions.append({'action':'restart_scheduler','pid':pid});controller=pid;scheduler_live=True
            else:alerts.append({'kind':'scheduler_restart_limit','last_hour':len(history)})
            memory['scheduler_restarts']=history
        elif (campaign/'campaign_status.json').exists() and now-(campaign/'campaign_status.json').stat().st_mtime>180:
            alerts.append({'kind':'scheduler_heartbeat_stale','pid':controller})
    active=[]
    for job in state.get('active',[]):
        folder=campaign/job['model']/job['task'];progress=read(folder/'progress.json',{})
        stamp=folder/'progress.json';age=now-stamp.stat().st_mtime if stamp.exists() else now-time.mktime(time.strptime(job['started_at'],'%Y-%m-%d %H:%M:%S'))
        limit=max(1800,BUDGETS.get(job['task'],0)/5+300)
        script=('scripts/run_parallel_vsibench.py' if job.get('execution_strategy')=='video_data_parallel'
                else 'scripts/run_qwen_matched_vsibench.py' if job['model']=='qwen3_5' and job['task']=='vsibench'
                else 'scripts/run_official_evaluation.py')
        alive=matching_process(job.get('pid'),script)
        active.append({'id':job['id'],'pid':job['pid'],'process_alive':alive,'gpus':job['gpus'],'completed':progress.get('completed',0),'expected':progress.get('expected'),'seconds_since_progress':round(age),'stall_alert_threshold_seconds':round(limit)})
        if job.get('execution_strategy')=='video_data_parallel':
            replicas=read(folder/'parallel/status.json',{}).get('active',[])
            active[-1]['replicas']=[{**replica,'process_alive':matching_process(replica.get('pid'),script)} for replica in replicas]
            active[-1]['execution_strategy']='video_data_parallel'
        if alive and age>limit:alerts.append({'kind':'evaluation_progress_stale','id':job['id'],'seconds':round(age),'action':'inspect_log; worker retained'})
    failed=[{'id':j['id'],'status':j['status'],'log':j.get('log')} for j in state.get('finished',[]) if j.get('status','').startswith('failed')]
    alerts.extend({'kind':'evaluation_failed',**j} for j in failed)
    for path in campaign.glob('*/*/score_review.json'):
        review=read(path,{})
        if review.get('blocks_capability_comparison'):
            alerts.append({'kind':'score_review_required','task':str(path.parent.relative_to(campaign)),'reason':review.get('reason')})
    if state.get('comparison_report_error'):alerts.append({'kind':'comparison_report_error','error':state['comparison_report_error']})
    status_path=ROOT/'models/Qwen2.5-VL-7B-Instruct/download_status.json';download=read(status_path,{})
    if download:
        downloaded=download.get('downloaded_bytes',0)
        if downloaded!=memory.get('download_bytes'):
            memory.update(download_bytes=downloaded,download_last_advance=now)
        age=now-memory.get('download_last_advance',now)
        pid=download.get('pid');live=matching_process(pid,'scripts/download_qwen25_vl_7b.py')
        download['process_alive']=live;download['seconds_without_byte_progress']=round(age)
        if download.get('status')!='complete':
            history=[t for t in memory.get('download_restarts',[]) if now-t<3600]
            stalled=live and age>1200
            if (not live or stalled) and len(history)<3:
                task=Path(download['tmp'])
                plan=read(task/'download_plan.json')
                if plan and plan.get('repo_id')=='Qwen/Qwen2.5-VL-7B-Instruct':
                    if stalled:
                        os.kill(pid,signal.SIGTERM)
                        for _ in range(50):
                            if not matching_process(pid,'scripts/download_qwen25_vl_7b.py'):break
                            time.sleep(.1)
                    if not matching_process(pid,'scripts/download_qwen25_vl_7b.py'):
                        command=[str(ROOT/'.venv-vsibench/bin/python'),'-u',str(ROOT/'scripts/download_qwen25_vl_7b.py'),'--tmp',str(task)]
                        newpid=launch(command,task/'download.log',task);history.append(now)
                        memory['download_last_advance']=now
                        actions.append({'action':'resume_download','pid':newpid,'same_revision':plan['revision'],'reason':'no_byte_progress_20_minutes' if stalled else 'process_exited'})
                else:alerts.append({'kind':'download_resume_plan_missing','tmp':str(task)})
            elif not live or stalled:alerts.append({'kind':'download_restart_limit','last_hour':len(history)})
            memory['download_restarts']=history
        else:
            manifest=read(status_path.parent/'download_manifest.json',{})
            if not manifest.get('verified'):alerts.append({'kind':'download_verification_missing'})
    else:alerts.append({'kind':'download_status_missing'})
    gpu=[]
    try:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
        for line in lines:
            index,used,util=[v.strip() for v in line.split(',')];gpu.append({'index':index,'memory_used_mib':int(used),'utilization_percent':int(util)})
    except Exception as exc:alerts.append({'kind':'gpu_status_unavailable','error':str(exc)})
    finished=len(state.get('finished',[]));remaining=bool(state.get('active') or state.get('queued') or download.get('status')!='complete')
    report={'updated_at':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'monitor_pid':os.getpid(),'monitor_tmp':os.environ.get('TMPDIR'),'status':'monitoring' if remaining else 'finished_with_review_items' if alerts else 'finished',
       'scheduler':{'pid':controller,'alive':scheduler_live,'updated_at':state.get('updated_at')},
       'counts':{'finished':finished,'active':len(active),'queued':len(state.get('queued',[])),'paused':len(state.get('paused',[])),'failed':len(failed)},
       'active':active,'download':download,'gpus':gpu,'alerts':alerts,'actions_this_check':actions}
    write(campaign/'supervision_status.json',report);write(campaign/'monitor_memory.json',memory)
    transition=json.dumps(alerts,sort_keys=True,ensure_ascii=False)
    if actions or transition!=memory.get('previous_alerts'):
        with (campaign/'supervision_events.jsonl').open('a') as f:f.write(json.dumps({'time':report['updated_at'],'actions':actions,'alerts':alerts},ensure_ascii=False)+'\n')
        print(report['updated_at'],'actions',actions,'alerts',alerts,flush=True)
        memory['previous_alerts']=transition
    return remaining


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,default=ROOT/'results/official-aligned-20261024');p.add_argument('--ensure-running',action='store_true');p.add_argument('--interval',type=int,default=60);args=p.parse_args();args.campaign=args.campaign.resolve()
    if args.ensure_running:
        old=read(args.campaign/'supervision_status.json',{})
        if matching_process(old.get('monitor_pid'),'scripts/monitor_evaluation_campaign.py'):
            print('Monitor already running',old['monitor_pid']);return
        if not work_remaining(args.campaign):print('Authorized background work is finished');return
        tmp=Path(tempfile.mkdtemp(prefix='codex-icml2027-campaign-monitor-',dir='/tmp'));(tmp/'.active').touch()
        pid=launch([str(ROOT/'.venv-vsibench/bin/python'),'-u',str(Path(__file__).resolve()),'--campaign',str(args.campaign),'--interval',str(args.interval)],tmp/'monitor.log',tmp)
        print('Started monitor',pid,'logs',tmp);return
    lock=(args.campaign/'monitor.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    tmp=Path(os.environ.get('TMPDIR','/tmp'))
    own_tmp=tmp.name.startswith('codex-icml2027-campaign-monitor-')
    if own_tmp:atexit.register((tmp/'.active').unlink,missing_ok=True)
    signal.signal(signal.SIGTERM,lambda signum,frame:sys.exit(0))
    memory=read(args.campaign/'monitor_memory.json',{})
    while True:
        try:
            if not snapshot(args,memory):return
        except Exception as exc:
            print(datetime.datetime.now().isoformat(),type(exc).__name__,str(exc),flush=True)
        time.sleep(args.interval)


if __name__=='__main__':main()
