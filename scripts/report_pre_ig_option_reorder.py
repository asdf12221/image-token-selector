"""Summarize paired accuracy and old-letter persistence after changing choices."""
import argparse
from collections import Counter
import json
from pathlib import Path
from run_pre_ig_option_reorder import OUT, read, write_json

KEYS = ('original_full', 'original_mean', 'reordered_full', 'reordered_mean')


def summarize(rows):
    def tally(r, c):
        v = r['conditions'][c]
        if v['terminal_correct']:
            return 'gold_identity'
        if v['terminal_letter'] == r['gold']:
            return 'original_gold_letter'
        if v['mapped_original_letter']:
            return 'other_identity'
        return 'invalid'
    shared = [r for r in rows if all(r['conditions'][k]['terminal_correct'] for k in KEYS[:2])]
    correct = {k: sum(r['conditions'][k]['terminal_correct'] for r in rows) for k in KEYS}
    return dict(n=len(rows), correct=correct,
                old_letter_analysis_subset='Both original-order predictions correct; every gold candidate moved.',
                old_letter_analysis_n=len(shared),
                old_letter_analysis={k: dict(Counter(tally(r,k) for r in shared)) for k in KEYS[2:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    manifest = read(OUT/'manifest.json')
    rows = [read(f) for i in manifest['plan'] if (f := OUT/'rows'/f'{i["row_index"]:05d}.json').exists()]
    if not args.partial:
        assert len(rows) == len(manifest['plan']), f'{len(rows)}/{len(manifest["plan"])} complete'
    layouts = sorted({r['kind'] for r in rows})
    gpu_group = lambda r: ','.join(map(str, r.get('physical_gpus', [4,5,6])))
    data = dict(all=summarize(rows),
                by_layout={g:summarize([r for r in rows if r['kind'] == g]) for g in layouts},
                by_execution={g:summarize([r for r in rows if gpu_group(r) == g]) for g in sorted(set(map(gpu_group,rows)))})
    write_json(OUT/('diagnostics-partial.json' if args.partial else 'diagnostics.json'),data)
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
