"""Check whether explicitly labeled option-text echoes change the paired result."""
import argparse
from collections import Counter
import re

from run_cross_dataset_pre_ig_option_reorder import KEYS, OUT, TASKS, paired, path, read, write


def norm(s):
    return ' '.join(s.strip().rstrip('.').split()).casefold()


def label_text_echo(v,prompt,task,letters):
    if v['mapped_original_letter'] is not None or v['generation']['budget_exhausted']:
        return None
    line_pattern = r'\(([A-F])\)\s+(.+)' if task=='cv_bench' else r'([A-F])\)\s+(.+)'
    options = dict(re.findall(f'^{line_pattern}$',prompt,re.M))
    if set(options)!=set(letters):
        return None
    text=v['prediction'].strip().strip('`* ')
    match=re.fullmatch(line_pattern,text)
    return match[1] if match and match[1] in options and norm(match[2])==norm(options[match[1]]) else None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    m=read(OUT/'manifest.json')
    if not args.partial:
        assert all(path(i).exists() for i in m['plan'])
    result={}
    for task in TASKS:
        rows=[]
        echoes=Counter()
        task_effects={}
        for item in m['plan']:
            if item['task']!=task or not path(item).exists():
                continue
            row=read(path(item))
            letters='ABCDEF'[:len(row['new_to_original'])]
            for k,v in row['conditions'].items():
                reordered=k.startswith('reordered')
                label=label_text_echo(v,row['reordered_prompt' if reordered else 'original_prompt'],task,letters)
                mapped=letters[row['new_to_original'][letters.index(label)]] if label and reordered else label
                v['echo_correct']=v['terminal_correct'] or mapped==row['gold']
                if label:
                    echoes[k]+=1
            rows.append(row)
        if not rows:
            continue
        for s in sorted({r['stratum'] for r in rows}):
            vals=[r for r in rows if r['stratum']==s]
            task_effects[s]={'n':len(vals),'strict_correct':{k:sum(r['conditions'][k]['terminal_correct'] for r in vals) for k in KEYS}}
        result[task]={'n':len(rows),'rescored_echoes':dict(echoes),'by_stratum':task_effects,
              'echo_pairs':[paired(rows,b,a,field='echo_correct') for a,b in [(KEYS[0],KEYS[1]),(KEYS[2],KEYS[3])]]}
    write(OUT/('sensitivity-partial.json' if args.partial else 'sensitivity.json'),result)
    for t,x in result.items():
        print(t,x['n'],x['rescored_echoes'],[(round(y['gain_pp'],2),y['ci95_pp']) for y in x['echo_pairs']])


if __name__=='__main__':main()
