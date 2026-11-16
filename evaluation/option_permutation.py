"""Label-blind SpinBench option permutations and complete-answer selection."""
import hashlib
import random
import re
from collections import Counter


OUTPUT_RULE = (
    '\nGive a brief justification using the visible evidence and the stated viewpoint '
    'or transformation (at most two sentences, 70 words). Check that your choice '
    'matches that justification. Finish with exactly one final tag '
    '<answer>X</answer>, replacing X with one available capital option letter.'
)


def layout(row):
    task=row['metadata']['task_type']
    if any(s in task for s in ['rotation_classification','spatial_relation','spatial_relationship']):
        return 'text',2
    if any(s in task for s in ['canonical_view','rotation_selection','mental_rotation']):
        return 'reference_images',len(row['images'])-1
    if 'identity' in task:
        return 'candidate_images',len(row['images'])
    raise ValueError(f'Unsupported task: {task}')


def balanced_permutations(row,index):
    """Identity and a randomized cycle: each candidate occupies each slot once."""
    _,c=layout(row)
    seed=int(hashlib.sha256(f'balanced-options-20261116-{index}'.encode()).hexdigest()[:16],16)
    cycle=list(range(c));random.Random(seed).shuffle(cycle)
    step={cycle[k]:cycle[(k+1)%c] for k in range(c)}
    result=[list(range(c))]
    for _ in range(1,c):result.append([step[j] for j in result[-1]])
    assert len({tuple(p) for p in result})==c
    assert all(sorted(p[k] for p in result)==list(range(c)) for k in range(c))
    return result


def transform(row,permutation):
    """permutation[new slot] = original candidate; never reads row['answer']."""
    kind,c=layout(row);p=list(permutation)
    assert sorted(p)==list(range(c))
    problem=row['problem'];order=list(range(len(row['images'])))
    meanings=None
    if kind=='text':
        matches=list(re.finditer(r'\b([AB])\s*[.:]\s*',problem))
        assert [m.group(1) for m in matches]==['A','B']
        end=problem.find('\n',matches[1].end());end=len(problem) if end<0 else end
        meanings=[problem[matches[0].end():matches[1].start()].strip().rstrip(',').strip(),problem[matches[1].end():end].strip()]
        assert all(meanings) and all(len(s)<100 for s in meanings)
        problem=problem[:matches[0].start()]+'A. '+meanings[p[0]]+'\nB. '+meanings[p[1]]+problem[end:]
    elif kind=='reference_images':order=[0]+[j+1 for j in p]
    else:order=p
    # Preserve the task and viewpoint; replace only its old answer-format line.
    problem=re.sub(r'Only answer[^\n]*','',problem,flags=re.I).strip()+OUTPUT_RULE
    return dict(problem=problem,images=[row['images'][j] for j in order],image_order=order,
        new_to_original=p,letters=list('ABCD'[:c]),original_meanings=meanings,kind=kind)


def assess(text,letters,exhausted=False):
    tags=re.findall(r'<answer>\s*([A-D])\s*</answer>',text)
    terminal=re.search(r'<answer>\s*([A-D])\s*</answer>\s*$',text)
    rationale=re.sub(r'<answer>.*?</answer>','',text,flags=re.S).strip()
    errors=[]
    if exhausted:errors.append('budget_exhausted')
    if len(tags)!=1 or not terminal:errors.append('missing_or_nonunique_final_tag')
    answer=tags[-1] if tags else None
    if answer not in letters:errors.append('answer_outside_options')
    if len(re.findall(r'\b\w+\b',rationale))<3:errors.append('missing_justification')
    if set(re.findall(r'\b[A-D]\b',rationale))-set(letters):errors.append('nonexistent_option_reference')
    conclusions=re.findall(r'(?:correct\s+(?:answer|choice|option)\s+is|final\s+answer\s*:)\s*\*{0,2}([A-D])\b',rationale)
    if answer and any(c!=answer for c in conclusions):errors.append('explicit_conclusion_conflict')
    return dict(valid=not errors,answer=answer,rationale=rationale,errors=errors)


def votes(trials):
    counts=Counter(t['mapped_answer'] for t in trials if t['quality']['valid'])
    ranked=counts.most_common();winner=ranked[0][0] if ranked and (len(ranked)==1 or ranked[0][1]>ranked[1][1]) else None
    return dict(counts=dict(counts),winner=winner,valid_trials=sum(counts.values()),
        disagreement=len(counts)>1,needs_review=len(counts)!=1 or sum(counts.values())<len(trials))
