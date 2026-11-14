"""Build visual evidence sheets for Gold-IG-associated SAE feature candidates."""
import json,math,textwrap
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/gold-ig-sae-spinbench-20261112';font=ImageFont.load_default()
for layer in (3,15,31):
 p=OUT/f'layer{layer:02d}_summary.json'
 if not p.exists():continue
 data=json.loads(p.read_text())
 for f in data['features'][:8]:
  ex=f['examples'];canvas=Image.new('RGB',(960,60+math.ceil(len(ex)/4)*230),'white');d=ImageDraw.Draw(canvas)
  d.text((12,8),f'Layer {layer} feature {f["feature_id"]}: Gold-IG top 10% vs other positions',fill='black',font=font)
  d.text((12,28),f'Activation frequency {f["selected_activation_frequency"]:.3f} vs {f["other_activation_frequency"]:.3f} | positions, not local receptive fields',fill='black',font=font)
  for k,x in enumerate(ex):
   img=Image.open(ROOT/'datasets/SpinBench'/x['image']).convert('RGB');t,h,w=x['grid'];h//=2;w//=2;j=x['token_index'];assert t==1 and 0<=j<h*w
   dr=ImageDraw.Draw(img);col=j%w;row=j//w;box=(col*img.width/w,row*img.height/h,(col+1)*img.width/w,(row+1)*img.height/h);dr.rectangle(box,outline='red',width=max(2,img.width//200))
   img.thumbnail((228,155));px=12+(k%4)*240;py=60+(k//4)*230;canvas.paste(img,(px,py));d.text((px,py+160),f'row {x["row_index"]} image {x["image_index"]} act {x["activation"]:.3g}',fill='black',font=font)
   for line_i,line in enumerate(textwrap.wrap(x['task'],width=27)[:2]):d.text((px,py+177+line_i*14),line,fill='black',font=font)
  dpath=OUT/'examples';dpath.mkdir(exist_ok=True);canvas.save(dpath/f'layer{layer:02d}_feature{f["feature_id"]:05d}.png')
