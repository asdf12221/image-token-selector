"""Rescore unambiguous terminal option-text answers in the 0/7 GPU campaign."""
import argparse
import re
import time

import run_more_pre_ig_option_reorder as exp


def terminal_echo(v,prompt,task,letters):
    if v['mapped_original_letter'] is not None or v['generation']['budget_exhausted']:
        return None
    for raw in reversed(v['prediction'].splitlines()):
        text=raw.strip().strip('`* ').strip()
        if not text or re.fullmatch(r'```(?:\w+)?',text):
            continue
        text=re.sub(r'^(?:(?:therefore[, ]+)?(?:the )?(?:correct |final )?answer (?:is|:))\s*',
                    '',text,count=1,flags=re.I).strip('`* ')
        return exp.echo(dict(v,prediction=text),prompt,task,letters)
    return None


def main():
    exp.report.OUT=exp.OUT
    exp.report.label_text_echo=terminal_echo
    manifest=exp.read(exp.OUT/'manifest.json')
    for task in exp.TASKS:
        # The live worker owns its standard summary. Audit to a separate output.
        output=exp.OUT/f'terminal-echo-audit-{task}.json'
        raw_write=exp.report.write
        try:
            exp.report.write=lambda _,v:raw_write(output,v)
            z=exp.report.report_task(task,manifest)
        finally:
            exp.report.write=raw_write
        if z:
            print(task,z['n'],z['expected'],z['counts'])
            print('reordered strict / terminal echo',
                  [(round(x['gain_pp'],2),x['ci95_pp']) for x in (z['comparisons'][1],z['echo_comparisons'][1])])


def watch():
    checkpoints=(64,128,256,512,1024,2048,4096)
    last=None
    while True:
        s=[exp.read(exp.OUT/f'progress-{task}.json') for task in exp.TASKS]
        current=tuple((x['phase'] if x['phase'] in {'done','failed'} else 'active',
                       sum(x['completed']>=k for k in checkpoints)) for x in s)
        if last!=current:
            main()
            last=current
        if all(x['phase'] in {'done','failed'} for x in s):
            return
        time.sleep(30)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch',action='store_true')
    if ap.parse_args().watch:
        watch()
    else:
        main()
