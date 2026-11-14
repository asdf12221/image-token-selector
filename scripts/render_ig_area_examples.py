"""Build an offline, interactive display of measured original-image token masks."""
import base64
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'results/ig-original-image-area-20261103'
examples=json.loads((folder/'examples.json').read_text())
images={}
for item in examples:
    key=str(item['row_index'])
    if key not in images:
        path=ROOT/'datasets/SpinBench'/item['image_path']
        mime='image/png' if path.suffix.lower()=='.png' else 'image/jpeg'
        images[key]=dict(width=item['original_width'],height=item['original_height'],
            data='data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode())
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>IG token 原图面积</title><style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:28px auto;padding:0 18px;background:#f7f8fa;color:#172033}
.controls{position:sticky;top:0;background:#f7f8faf5;padding:14px 0;display:flex;gap:24px;flex-wrap:wrap;z-index:5}
label{font-weight:600}select{margin-left:8px;padding:8px;font-size:15px}
section{background:white;padding:20px;margin:18px 0;border:1px solid #dfe4eb;border-radius:12px}
.pictures{display:grid;grid-template-columns:1fr 1fr;gap:20px}.pictures img,.pictures svg{width:100%;height:320px;object-fit:contain}
h2{font-size:18px}p{line-height:1.65}.legend{color:#536175}.metrics{font-weight:600}figure{margin:0}figcaption{text-align:center;color:#536175;font-size:14px}
@media(max-width:650px){.pictures{grid-template-columns:1fr}.pictures img,.pictures svg{height:230px}}
</style><h1>IG 选中 token 映射回原图</h1>
<p>这里展示三个固定样例的第一张图，仅用于理解空间分布。全量统计来自 2739 题、7037 个题内图像实例，见同目录 report.md。</p>
<div class="controls"><label>归因目标<select id="target"><option value="model">Model-IG</option><option value="gold">Gold-IG（使用正确答案）</option></select></label>
<label>保留比例<select id="percent"><option>10</option><option>25</option><option selected>50</option><option>75</option></select>%</label></div>
<p class="legend">红色格子：保留的 token 对应区域。绿色框：包住所有红格的最小矩形，其中空隙不算保留。网格对应不表示 token 只包含局部语义。</p>
<main id="cards"></main><script>
const examples=__EXAMPLES__,images=__IMAGES__;
const ns='http://www.w3.org/2000/svg';
function rect(svg,attrs){const el=document.createElementNS(ns,'rect');for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);svg.append(el);}
function render(){const target=document.getElementById('target').value,percent=Number(document.getElementById('percent').value),cards=document.getElementById('cards');cards.replaceChildren();
 for(const [key,img] of Object.entries(images)){
 const d=examples.find(x=>String(x.row_index)===key&&x.target===target&&x.percent===percent);
 if(!d)throw Error('Missing example mask');
 const section=document.createElement('section'),title=document.createElement('h2');title.textContent=`题号 ${key}，图 0 · ${d.task}`;section.append(title);
 const metric=document.createElement('p');metric.className='metrics';metric.textContent=`保留 ${d.selected}/${d.tokens} 个 token；网格面积 ${(100*d.area_fraction).toFixed(2)}%；外接框面积 ${(100*d.bbox_fraction).toFixed(2)}%`;section.append(metric);
 const pictures=document.createElement('div');pictures.className='pictures';
 const f1=document.createElement('figure'),original=document.createElement('img');original.src=img.data;original.alt='原图';f1.append(original);const c1=document.createElement('figcaption');c1.textContent='原图';f1.append(c1);pictures.append(f1);
 const f2=document.createElement('figure'),svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${img.width} ${img.height}`);svg.setAttribute('role','img');svg.setAttribute('aria-label',`前${percent}% token空间掩码`);const background=document.createElementNS(ns,'image');background.setAttribute('href',img.data);background.setAttribute('width',img.width);background.setAttribute('height',img.height);svg.append(background);
 const w=img.width/d.merged_grid_width,h=img.height/d.merged_grid_height;
 for(const index of d.selected_indices)rect(svg,{x:(index%d.merged_grid_width)*w,y:Math.floor(index/d.merged_grid_width)*h,width:w,height:h,fill:'#ff364d','fill-opacity':'.4',stroke:'#ff364d','stroke-width':'.4'});
 const [x0,y0,x1,y1]=d.bbox_xyxy;rect(svg,{x:x0,y:y0,width:x1-x0,height:y1-y0,fill:'none',stroke:'#00a65a','stroke-width':Math.max(img.width,img.height)/180});f2.append(svg);const c2=document.createElement('figcaption');c2.textContent='选中网格与外接框';f2.append(c2);pictures.append(f2);section.append(pictures);cards.append(section);
 }}
document.getElementById('target').addEventListener('change',render);document.getElementById('percent').addEventListener('change',render);render();
</script></html>"""
html=html.replace('__EXAMPLES__',json.dumps(examples,ensure_ascii=False)).replace('__IMAGES__',json.dumps(images))
(folder/'examples.html').write_text(html)
print(folder/'examples.html')
