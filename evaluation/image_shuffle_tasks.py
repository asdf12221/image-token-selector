"""Task strata and metrics for a paired post-encoder image-token experiment."""
import hashlib
import re

TASKS=['cv_bench','blink','embspatial','mmsi_bench','spinbench','mindcube_tinybench',
       'ssi_bench','spacecast','multihopspatial','3dsrbench','mmvp']


def stratum(task,row):
    if task=='cv_bench':return row['task']
    if task=='blink':return row['sub_task']
    if task=='embspatial':return row['relation']
    if task=='mmsi_bench':return row['question_type']
    if task=='ssi_bench':return row['task']
    if task=='spacecast':return row['level']+' / '+row['type']
    if task=='multihopspatial':return row['hop']+' / '+row['view']
    if task=='3dsrbench':return row['category']
    if task=='mindcube_tinybench':
        cat=row['category']
        return ' / '.join([cat[0],cat[1].replace('-',''),cat[2]])
    if task=='mmvp':return 'visual_discrimination'
    if task=='spinbench':
        t=row['metadata']['task_type']
        if 'mental_rotation'in t:return t
        if t.startswith('infinigen_rotation_selection'):
            return 'infinigen_rotation_selection_'+('full_occlusion'if 'full_occlusion'in t else 'partial_occlusion'if 'partial_occlusion'in t else 'no_occlusion')
        if 'transformation'in t:return 'infinigen_spatial_transformation_'+('without_premise'if 'wo_premise'in t else 'with_premise')
        if t.startswith('infinigen_'):return t
        entity=t.split('_')[0]
        if 'identity'in t:return entity+'_identity'
        if 'rotation_classification'in t:
            return t if entity=='face'else entity+'_rotation_classification'
        if 'canonical_view_selection'in t:
            return entity+'_canonical_view_selection'+('_own_perspective'if 'own_perspective'in t else '_viewer_perspective'if 'viewer_perspective'in t else '')
        return t
    raise KeyError(task)


def question_key(task,row,index):
    if task=='3dsrbench':return str(row.get('qid',row['index']))
    if task=='mmvp':return str((int(row['Index'])-1)//2)
    return str(row.get('id',row.get('idx',index)))


def normalized_metrics(task,score):
    if task in ['spinbench','mindcube_tinybench','ssi_bench','spacecast']:
        r={'accuracy':float(score['correct'])}
        if task=='ssi_bench':r['pairwise_accuracy']=float(score['pairwise'])
        return r
    if task in ['cv_bench','blink','embspatial','mmvp']:
        key={'cv_bench':'cv_bench_acc','blink':'blink_acc','embspatial':'embspatial_acc','mmvp':'mmvp_accuracy'}[task]
        return {'accuracy':float(score[key]['is_correct'])}
    if task=='mmsi_bench':return {'accuracy':float(score['average']['score'])}
    if task=='3dsrbench':return {'accuracy':float(score['vanilla_accuracy']['score'])}
    if task=='multihopspatial':
        v=score['mcq_acc'];correct=bool(v['mcq_correct']);iou=v['iou']
        return {'accuracy':float(correct),'acc50iou':float(correct and iou is not None and iou>=.5)}
    raise KeyError(task)


def scene_hints(task,row):
    if task=='embspatial':return [str(row['data_source'])+':'+str(row['scene_id'])]
    if task=='spacecast':return [str(row['dataset'])+':'+str(row['scene_id'])]
    if task=='mindcube_tinybench':
        return [re.sub(r'_q\d+.*$','',str(row['id']))]
    if task=='3dsrbench':return ['qid:'+str(row['qid'])]
    if task=='mmvp':return ['pair:'+str((int(row['Index'])-1)//2)]
    return []


def seed_for(task,index,image,seed):
    return int.from_bytes(hashlib.sha256(f'{task}:{index}:{image}:{seed}'.encode()).digest()[:8],'big')
