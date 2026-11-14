"""Render six audited SpinBench answer flips from existing predictions (CPU only)."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
SHUFFLE = ROOT / 'results/spinbench-qwen35-gpu4-patch-token-shuffle-20261101/qwen3_5/spinbench/predictions.jsonl'
DATA = ROOT / 'datasets/SpinBench/test.jsonl'
OUT = SHUFFLE.parents[2] / 'case_studies'
FONT = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
CASES = [
    (45, '汽车视角选择', '哪张图展示汽车的右侧？\n左右以观察者面对车头时的视角定义。', ['正面参考', 'A', 'B', 'C']),
    (19, '汽车视角选择', '哪张图展示汽车的左侧？\n左右以观察者面对车头时的视角定义。', ['正面参考', 'A', 'B', 'C']),
    (58, '物体身份识别', '两张图是同一辆汽车的不同视角。\n哪张图展示的是另一辆汽车？', ['A', 'B', 'C']),
    (2212, '物体身份识别', '两张图是同一物体的不同视角。\n哪张图展示的是另一个物体？', ['A', 'B', 'C']),
    (901, '空间距离判断', '图中哪个物体离观察者更近？\nA. banana（香蕉）    B. pitcher base（水壶底座）', ['输入图片']),
    (938, '空间距离判断', '图中哪个物体离观察者更远？\nA. pudding box（布丁盒）    B. mustard bottle（芥末瓶）', ['输入图片']),
]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def font(size):
    return ImageFont.truetype(FONT, size)


def main():
    rows = read_jsonl(DATA)
    baseline_records, shuffled_records = read_jsonl(BASE), read_jsonl(SHUFFLE)
    baseline = {r['row_index']: r for r in baseline_records}
    shuffled = {r['row_index']: r for r in shuffled_records}
    assert len(baseline_records) == len(baseline) == len(rows) == 2739
    assert len(shuffled_records) == len(shuffled) == len(rows)
    assert set(baseline) == set(shuffled) == set(range(len(rows)))
    counts = {'wrong_to_correct': 0, 'correct_to_wrong': 0,
              'correct_to_correct': 0, 'wrong_to_wrong': 0}
    for index in baseline:
        a, b = baseline[index]['score']['correct'], shuffled[index]['score']['correct']
        key = ('correct' if a else 'wrong') + '_to_' + ('correct' if b else 'wrong')
        counts[key] += 1
    assert counts['wrong_to_correct'] == 116 and counts['correct_to_wrong'] == 134

    OUT.mkdir(parents=True, exist_ok=True)
    canvas = Image.new('RGB', (3200, 2520), '#f3f6fa')
    draw = ImageDraw.Draw(canvas)
    ink, muted = '#182638', '#5b6878'
    green, red = '#09744f', '#b43a40'

    def txt(x, y, value, size=32, color=ink, anchor=None):
        draw.text((x, y), value, font=font(size), fill=color, anchor=anchor)

    def centered(x, y, value, size=32, color=ink):
        txt(x, y, value, size, color, 'mt')

    txt(80, 45, '视觉 Token 打乱：答案翻转案例', 68)
    txt(82, 137, 'Qwen3.5-9B  ·  SpinBench  ·  每张图独立打乱编码后 / 合并后的视觉特征 Token', 34, muted)
    txt(82, 193, '全量 2,739 题：错→对 116 题， 对→错 134 题；以下各选 3 例。题号为 0 起始 row_index。', 30, muted)
    centered(827, 259, '错 → 对', 47, green)
    centered(2372, 259, '对 → 错', 47, red)

    selected = []
    for panel, (index, category, question, labels) in enumerate(CASES):
        row, before, after = rows[index], baseline[index], shuffled[index]
        improved = panel % 2 == 0
        assert before['score']['correct'] is (not improved)
        assert after['score']['correct'] is improved
        assert before['score']['parsed'] != after['score']['parsed']
        for record in [before, after]:
            assert record['score']['correct'] == (record['score']['parsed'] == row['answer'])
        assert len(labels) == len(row['images'])
        x, y, width, height = 80 + (panel % 2) * 1545, 335 + (panel // 2) * 690, 1495, 655
        accent = green if improved else red
        draw.rounded_rectangle((x, y, x+width, y+height), radius=24, fill='white', outline='#dce3ec', width=2)
        draw.rounded_rectangle((x+25, y+27, x+34, y+75), radius=4, fill=accent)
        txt(x+56, y+27, f'{category}  |  题号 {index}', 37)
        for line, text in enumerate(question.splitlines()):
            txt(x+32, y+91+line*44, text, 30)

        image_top, image_height = y+230, 300
        n = len(labels)
        slot = (width-64-18*(n-1)) / n
        for j, (rel, label) in enumerate(zip(row['images'], labels)):
            left = round(x+32+j*(slot+18))
            right = round(left+slot)
            centered((left+right)//2, y+190, label, 29)
            draw.rounded_rectangle((left, image_top, right, image_top+image_height), radius=10, fill='#f3f5f8')
            original = Image.open(ROOT/'datasets/SpinBench'/rel).convert('RGB')
            fitted = ImageOps.contain(original, (right-left-8, image_height-8), Image.Resampling.LANCZOS)
            canvas.paste(fitted, (left+(right-left-fitted.width)//2, image_top+(image_height-fitted.height)//2))

        box_y = y+551
        positions = [(x+30, 470, '打乱前', before), (x+518, 470, '打乱后', after)]
        for left, box_width, label, record in positions:
            ok = record['score']['correct']
            color, fill = (green, '#eaf7f1') if ok else (red, '#fff0f0')
            draw.rounded_rectangle((left, box_y, left+box_width, box_y+78), radius=12, fill=fill)
            txt(left+17, box_y+8, f'{label}  {"正确" if ok else "错误"}', 24, color)
            output = record['prediction'].strip()
            txt(left+17, box_y+36, output, 29 if len(output)>4 else 33, color)
        draw.rounded_rectangle((x+1006, box_y, x+width-30, box_y+78), radius=12, fill='#eef2f8')
        txt(x+1023, box_y+8, '标准答案', 24, muted)
        txt(x+1023, box_y+36, row['answer'], 33)
        selected.append({'row_index': index, 'direction': 'wrong_to_correct' if improved else 'correct_to_wrong',
                         'category_zh': category, 'display_question_zh': question,
                         'original_question': row['problem'], 'gold_answer': row['answer'],
                         'image_labels': labels, 'images': row['images'],
                         'baseline_record': before, 'shuffled_record': after})

    txt(82, 2430, '图中为原始输入图片；仅视觉特征 Token 的顺序被打乱，图片像素和图片间顺序保持原样。', 30, muted)
    txt(82, 2473, '题目为中文简述；原始英文题目、模型原始输出和来源校验值见配套 JSON。案例仅用于说明两类翻转。', 26, muted)
    png, pdf = OUT/'answer_flips.png', OUT/'answer_flips.pdf'
    canvas.save(png, dpi=(200, 200))
    canvas.save(pdf, 'PDF', resolution=200)
    audit = {'model': 'Qwen3.5-9B', 'benchmark': 'SpinBench', 'count': len(rows),
             'intervention': 'per-image post-encoder/post-merger pooler_output token permutation; pixels unchanged',
             'baseline_reference': '0% mean-replacement run: all original visual tokens retained',
             'selection': 'Three hand-selected examples per flip direction, covering view selection, identity, and distance.',
             'pair_counts': counts, 'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in [BASE, SHUFFLE, DATA]}, 'cases': selected}
    (OUT/'answer_flips.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'png': str(png), 'pdf': str(pdf), 'pair_counts': counts}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
