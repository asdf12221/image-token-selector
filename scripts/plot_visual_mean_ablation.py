"""Export a standalone accuracy curve from validated ablation results."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = json.loads((args.campaign/'curve.json').read_text())['results']
    x = [r['percent'] for r in rows]
    y = [r['accuracy']*100 for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(x, y, marker='o', linewidth=2, color='#2563eb')
    for px, py in zip(x, y):
        ax.annotate(f'{py:.2f}%', (px, py), xytext=(0, 9),
                    textcoords='offset points', ha='center', fontsize=10)
    ax.set(xlabel='Visual tokens replaced by per-image mean (%)',
           ylabel='Accuracy (%)', title='Qwen3.5-9B / SpinBench (2,739 questions)',
           xticks=x, xlim=(-4, 104))
    span = max(y)-min(y)
    ax.set_ylim(max(0, min(y)-max(3, span*.15)), min(100, max(y)+max(4, span*.2)))
    ax.grid(alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(args.campaign/'accuracy_curve.png', dpi=200)
    fig.savefig(args.campaign/'accuracy_curve.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
