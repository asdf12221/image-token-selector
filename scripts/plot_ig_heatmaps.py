"""Deterministic scientific overlays of real top-p% IG masks on original images."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CASES = [(0, '汽车视角'), (315, '人脸身份'), (1655, '物体前后移动'),
         (138, '汽车身份比较'), (2205, '物体身份'), (2619, '物体心理旋转')]
FONT = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
PALETTE = [(89, 18, 90), (177, 41, 91), (231, 82, 57), (250, 155, 44), (252, 249, 153)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def color(value):
    v = max(0.0, min(1.0, value)) * (len(PALETTE) - 1)
    left = min(int(v), len(PALETTE) - 2)
    fraction = v - left
    return tuple(round(a + (b-a)*fraction) for a, b in zip(PALETTE[left], PALETTE[left+1]))


def font(size):
    return ImageFont.truetype(FONT, size)


def overlay(original, height, width, selected, scores, display_size=None):
    """Grid footprints partition the original image; never interpolate attribution."""
    base = original.convert('RGB')
    if display_size:
        base = base.resize(display_size, Image.Resampling.LANCZOS)
    image_width, image_height = base.size
    rgba = Image.new('RGBA', base.size, (0, 0, 0, 0))
    paint = ImageDraw.Draw(rgba)
    mask = Image.new('L', base.size, 0)
    mask_draw = ImageDraw.Draw(mask)
    low = min(scores[i] for i in selected)
    high = max(scores[i] for i in selected)
    boxes = []
    for rank, i in enumerate(selected):
        row, column = divmod(i, width)
        # Half-open, shared boundaries: pixel rounding is only for rendering.
        x0, x1 = round(column*image_width/width), round((column+1)*image_width/width)
        y0, y1 = round(row*image_height/height), round((row+1)*image_height/height)
        value = (scores[i]-low)/(high-low) if high > low else 1.0
        paint.rectangle([x0, y0, x1-1, y1-1], fill=(*color(value), 185))
        mask_draw.rectangle([x0, y0, x1-1, y1-1], fill=255)
        boxes.append(dict(token_index=i,rank=rank+1,signed_ig=scores[i],
            original_xyxy=[column*original.width/width,row*original.height/height,
                           (column+1)*original.width/width,(row+1)*original.height/height]))
    result = Image.alpha_composite(base.convert('RGBA'), rgba).convert('RGB')
    # Thin outlines show the actual selected token cells, not a smooth saliency guess.
    draw = ImageDraw.Draw(result)
    for i in selected:
        row, column = divmod(i,width)
        xy=[round(column*image_width/width),round(row*image_height/height),
            round((column+1)*image_width/width)-1,round((row+1)*image_height/height)-1]
        draw.rectangle(xy,outline=(255,255,255),width=1)
    return result, mask, boxes, low, high


def gradient(draw, x, y, width=220, height=13):
    for dx in range(width):
        draw.line([(x+dx,y),(x+dx,y+height)],fill=color(dx/(width-1)))


def make_card(original, title, row_index, record, percent):
    panel_width, image_height, margin = 470, 300, 24
    canvas = Image.new('RGB',(3*panel_width+2*margin,450),'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((margin,7),f'{title} · 题 {row_index}，图 0',font=font(24),fill='#172033')
    headers=['原图',f'Model-IG 前 {percent}%',f'Gold-IG 前 {percent}%（使用正确答案）']
    scale=min((panel_width-28)/original.width,image_height/original.height)
    displayed=(max(1,round(original.width*scale)),max(1,round(original.height*scale)))
    for column,header in enumerate(headers):
        x=margin+column*panel_width
        draw.text((x,43),header,font=font(20),fill='#172033')
        if column==0:
            plot=original.resize(displayed,Image.Resampling.LANCZOS)
        else:
            r=record['model' if column==1 else 'gold']
            plot,_,_,_,_=overlay(original,r['grid_height'],r['grid_width'],r['selected_indices'],r['scores'],displayed)
        offset=(x+(panel_width-28-displayed[0])//2,82+(image_height-displayed[1])//2)
        canvas.paste(plot,offset)
        if column:
            r=record['model' if column==1 else 'gold']
            draw.text((x,388),f'{len(r["selected_indices"])}/{r["tokens"]} token · 面积 {100*len(r["selected_indices"])/r["tokens"]:.2f}%',font=font(18),fill='#172033')
            gradient(draw,x,422,160,10)
            draw.text((x+170,411),f'IG {r["scale_min"]:.3g} → {r["scale_max"]:.3g}',font=font(15),fill='#566176')
        else:
            draw.text((x,388),f'{original.width}×{original.height} 原图像素',font=font(18),fill='#566176')
            draw.text((x,417),'颜色仅覆盖选中的 token 网格',font=font(16),fill='#566176')
    return canvas


def make_sheet(cards, percent):
    width=cards[0].width
    sheet=Image.new('RGB',(width,155+sum(c.height+18 for c in cards)), '#edf1f6')
    draw=ImageDraw.Draw(sheet)
    draw.text((24,12),f'IG 前 {percent}% token 在原图中的位置',font=font(32),fill='#172033')
    draw.text((24,60),'黄色：较高 IG；紫红色：较低 IG。每张热力图按选中 token 的分数独立归一化。',font=font(20),fill='#465267')
    draw.text((24,95),'只绘制真实选中网格，不平滑；空白区域保留原图。Gold-IG 使用正确答案。',font=font(20),fill='#465267')
    y=145
    for card in cards:
        sheet.paste(card,(0,y));y+=card.height+18
    return sheet


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--percent',type=int,choices=[10,25,50,75],default=50)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    args.output=args.output or ROOT/f'results/ig-top{args.percent}-heatmaps-20261103'
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in (ROOT/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    campaign=ROOT/'results/object-region-spinbench-20261103'
    cache=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
    historical={}
    ids={i for i,_ in CASES}
    for target in ['model','gold']:
        p=cache.parent/'experiments'/f'{target}_keep_{args.percent:03d}'/'predictions.jsonl'
        historical[target]={r['row_index']:r for r in map(json.loads,p.read_text().splitlines()) if r['row_index'] in ids}
    records=[];cards=[]
    for index,title in CASES:
        row=rows[index];image_path=ROOT/'datasets/SpinBench'/row['images'][0]
        original=Image.open(image_path).convert('RGB')
        mapping_path=campaign/'rows'/f'{index:05d}'/'mapping.json'
        mapping=json.loads(mapping_path.read_text())['images'][0]
        t,h,w=mapping['image_grid_thw'];assert t==1 and h%2==w%2==0
        h//=2;w//=2;n=h*w;assert n==mapping['tokens']
        record=dict(row_index=index,image_index=0,task=row['metadata']['task_type'],
            question=row['problem'],image_path=str(image_path),image_sha256=digest(image_path),
            original_size=list(original.size),mapping_sha256=digest(mapping_path))
        for target in ['model','gold']:
            attribution_path=cache/target/f'{index:05d}.json'
            attribution=json.loads(attribution_path.read_text());scores=attribution['scores'][0]
            assert len(scores)==attribution['tokens_per_image'][0]==n and all(math.isfinite(s) for s in scores)
            selected=sorted(range(n),key=lambda i:(-scores[i],i))[:n*args.percent//100]
            assert selected==historical[target][index]['checks'][0]['kept_indices']
            assert len(selected)>0
            plot,mask,boxes,low,high=overlay(original,h,w,selected,scores)
            filename=f'row_{index:05d}_image_00_{target}_top{args.percent}.png'
            plot.save(args.output/filename)
            mask_name=f'row_{index:05d}_image_00_{target}_mask.png';mask.save(args.output/mask_name)
            record[target]=dict(tokens=n,retained=len(selected),grid_height=h,grid_width=w,
                selected_indices=selected,scores=scores,boxes=boxes,scale_min=low,scale_max=high,
                attribution_sha256=digest(attribution_path),overlay=filename,binary_mask=mask_name)
            # No non-selected pixels are changed in native-size exports.
            for y in range(original.height):
                for x in range(original.width):
                    if mask.getpixel((x,y))==0:
                        assert original.getpixel((x,y))==plot.getpixel((x,y))
        card=make_card(original,title,index,record,args.percent)
        card.save(args.output/f'row_{index:05d}_comparison.png')
        cards.append(card);records.append(record)
        print(f'row={index}: {n*args.percent//100}/{n} tokens; exact historical masks verified',flush=True)
    make_sheet(cards[:3],args.percent).save(args.output/'overview_1.png')
    make_sheet(cards[3:],args.percent).save(args.output/'overview_2.png')
    (args.output/'heatmap_data.json').write_text(json.dumps(dict(
        renderer_sha256=digest(Path(__file__)),percent=args.percent,
        selection=f'signed IG descending; ties by original index; floor(N*{args.percent}/100)',
        display='per-panel linear normalization of signed IG over selected tokens only; no smoothing; alpha=185/255; original image outside selected cells unchanged',
        selection_policy='Six fixed task examples, image 0; not selected by attribution strength, accuracy or overlap',
        historical_masks_verified=True,examples=records),ensure_ascii=False,indent=2)+'\n')
    lines=[f'# 原图上的前 {args.percent}% IG token 热力图','',
        '六个固定样例，均展示各题第一张图；每例并排为原图、Model-IG、Gold-IG（使用正确答案）。选中索引与历史实验逐项核对，不按准确率或热力图外观筛选。',
        '','![示例一](overview_1.png)','![示例二](overview_2.png)','',
        '颜色在各面板选中的 token 内，按真实有符号 IG 分数独立线性归一化，黄色最高，紫红较低。不同面板相同颜色不代表绝对分数相同；不使用平滑插值。',
        f'每图保留 floor(N×{args.percent}/100) 个 token；面积按真实网格计算。原始分数、索引、每格原图坐标、来源摘要见 heatmap_data.json。',
        f'原图尺寸的叠加图为 *_top{args.percent}.png，二值位置掩码为 *_mask.png；未选中像素与原图完全一致（已逐像素校验）。',
        '这些是最终视觉 token 的几何对应位置；token 已经过视觉上下文编码，不能解释为其只含该格图像的信息。',
        '',f'复现：`.venv-vsibench/bin/python scripts/plot_ig_heatmaps.py --percent {args.percent}`。']
    (args.output/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
