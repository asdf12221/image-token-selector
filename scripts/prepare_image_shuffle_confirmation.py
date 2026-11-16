"""Select new image/scene-disjoint questions for high-loss screening strata."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
RESOURCE=Path('/home/jingyue/icml2027')
sys.path.insert(0,str(ROOT))
from scripts.report_cross_task_image_shuffle import read_phase
from scripts.run_visual_ig_ablation import write_json
from evaluation.image_shuffle_tasks import scene_hints


def fingerprints(protocols,spec):
    result=[]
    for part in spec['content']:
        if part['type']=='image':
            im=protocols.image(part['image']);h=hashlib.sha256()
            h.update(str(im.size).encode());h.update(im.tobytes());result.append(h.hexdigest())
    return result


def main(args):
    import evaluation.protocols as p
    p.ROOT=RESOURCE
    summary,grouped=read_phase(args.output,'screen',require_complete=True)
    pools=json.loads((args.output/'sampling_pools.json').read_text())
    manifest=json.loads((args.output/'manifest.json').read_text())
    used_images=defaultdict(set);used_scenes=defaultdict(set);used_questions=defaultdict(set)
    for records in grouped.values():
        for r in records:
            used_images[r['task']].update(r['image_hashes'])
            used_scenes[r['task']].update(r['scene_hints'])
            used_questions[r['task']].add(r['row_index'])
    ranked=[r for r in summary['groups']if r['metric']=='accuracy'and r['complete']and r['loss_pp']>0 and r['n']>=16]
    ranked.sort(key=lambda r:-r['loss_pp'])
    control=next(r for r in summary['groups']if r['group_id']=='cv_bench::Count'and r['metric']=='accuracy')
    if not any(r['group_id']==control['group_id']for r in ranked):ranked.append(control)
    plans=[];selections=[];attempted=[];rows=None;cached_task=None
    for rank,r in enumerate(ranked,1):
        if len(selections)>=args.groups and any(s['group_id']=='cv_bench::Count'for s in selections):break
        if len(selections)>=args.groups and r['group_id']!='cv_bench::Count':continue
        task=r['task'];gid=r['group_id']
        if task!=cached_task:
            if rows is not None:del rows;gc.collect()
            rows=p.load_rows(task);cached_task=task
        chosen=[];overlap=0;previous=0
        for i in pools[gid]:
            if i in used_questions[task]:previous+=1;continue
            hints=scene_hints(task,rows[i])
            if any(h in used_scenes[task]for h in hints):overlap+=1;continue
            spec=p.sample(task,rows[i]);images=fingerprints(p,spec)
            if any(h in used_images[task]for h in images):overlap+=1;continue
            chosen.append(dict(task=task,row_index=i,group_id=gid,stratum=r['stratum'],phase='confirm',
                holdout_image_hashes=images,holdout_scene_hints=hints))
            if len(chosen)>=args.per_group:break
        info=dict(group_id=gid,screen_rank=rank,screen_loss_pp=r['loss_pp'],new_questions=len(chosen),
                  excluded_used_questions=previous,excluded_screen_image_or_scene_overlap=overlap)
        attempted.append(info)
        if len(chosen)<8:
            print('SKIP',info,flush=True);continue
        selections.append(info);plans.extend(chosen);print('SELECT',info,flush=True)
    write_json(args.output/'confirm_plan.json',plans)
    write_json(args.output/'confirmation_selection.json',dict(expected=len(plans),groups=selections,attempted=attempted,
        rule='Highest positive-loss screening strata, at least 16 screen questions and eight image/known-scene-disjoint remaining questions; up to eight eligible strata plus CV-Bench Count if eligible; up to 96 new questions each',
        independence='No decoded supplied image hash or available scene hint is shared with any screening question in the same benchmark; confirmation strata may still share scenes with one another',
        seeds=manifest['shuffle_seeds'],screen_manifest_sha256=hashlib.sha256((args.output/'manifest.json').read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((args.output/'confirm_plan.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print('CONFIRM',len(plans),'questions',len(selections),'strata',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--groups',type=int,default=8);ap.add_argument('--per-group',type=int,default=96)
    main(ap.parse_args())
