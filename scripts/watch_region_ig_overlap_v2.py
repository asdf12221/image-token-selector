"""Save new, immutable IG/region overlap snapshots as localization progresses."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT/'results/object-region-spinbench-v2-20261103')
    parser.add_argument('--output', type=Path, default=ROOT/'results/object-region-spinbench-v2-20261103/ig_overlap_progress')
    parser.add_argument('--every', type=int, default=100)
    args = parser.parse_args()
    assert args.every > 0
    # The analyzer's input campaign is fixed; reject mismatched monitoring inputs.
    assert args.campaign.resolve() == ROOT/'results/object-region-spinbench-v2-20261103'
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    latest = args.output/'latest.json'
    previous = json.loads(latest.read_text()).get('completed', 0) if latest.exists() else 0
    while True:
        if not (args.campaign/'run_status.json').exists():
            time.sleep(5)
            continue
        state = json.loads((args.campaign/'run_status.json').read_text())
        completed = len(list((args.campaign/'rows').glob('*/result.json')))
        terminal = state['status'] in ('complete', 'failed', 'validation_failed', 'controller_stopped',
                                      'smoke_validation_failed','localization_validation_failed',
                                      'overlap_validation_failed')
        if completed // args.every > previous // args.every or (terminal and completed > previous):
            destination = args.output/f'completed_{completed:05d}'
            subprocess.run([sys.executable, str(ROOT/'scripts/analyze_region_ig_overlap.py'),
                            '--output', str(destination), '--campaign', str(args.campaign)], cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)
            stats = json.loads((destination/'statistics.json').read_text())
            frozen = json.loads((destination/'snapshot.json').read_text())
            previous = sum(s['kind'] == 'automatic' for s in frozen['sources'])
            record = dict(completed=previous, campaign_status=state['status'],
                          report=str((destination/'report.md').relative_to(ROOT)),
                          frozen_at_utc=stats['frozen_at_utc'])
            temp = latest.with_suffix('.tmp')
            temp.write_text(json.dumps(record, indent=2)+'\n')
            temp.replace(latest)
            report_link = (destination/'report.md').relative_to(args.output)
            (args.output/'README.md').write_text(
                '# 持续重合核验\n\n'
                f'最新冻结批次：{previous} 道已完成题（成功与失败的总数）。'
                f' 定位成功样本数量及排除数见[报告]({report_link})。\n\n'
                '每增加约 100 道已完成题，或主实验结束时，保存一个新快照；'
                '按冻结清单复现，不覆盖先前阶段结果。自动与人工样本分开统计。\n')
            print(json.dumps(record), flush=True)
        if terminal:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
