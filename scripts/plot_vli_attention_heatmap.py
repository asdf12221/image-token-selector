"""Render VLI-style layer/head and image attention maps from captured outputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'results/vli-attention-spinbench-qwen35-20261110'
LAYERS=(3,7,11,15,19,23,27,31)


def arrays(row):
    return np.stack([np.asarray(row['layers'][str(layer)]['visual'],dtype=np.float64) for layer in LAYERS])


def metrics(data, heads, region, energy=0.4):
    flat=data.reshape(128,-1)
    weights=flat[heads].sum(axis=0)
    if not np.isfinite(weights).all() or weights.sum() <= 0: raise ValueError('Bad attention values')
    weights=weights/weights.sum()
    order=np.argsort(-weights,kind='stable')
    k=int(np.searchsorted(np.cumsum(weights[order]),energy,side='left'))+1
    # Paper Eq. 8 selects every token at or above the kth score, including ties.
    selected=np.flatnonzero(weights>=weights[order[k-1]])
    region=set(region);chosen=set(selected.tolist())
    intersection=len(region & chosen)
    return weights,dict(region_mass=float(weights[list(region)].sum()),
        region_fraction=len(region)/len(weights),selected=len(chosen),tokens=len(weights),
        selected_fraction=len(chosen)/len(weights),selected_region_precision=intersection/len(chosen),
        region_recall=intersection/len(region),mask_iou=intersection/len(region|chosen))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args();out=args.output
    manifest=json.loads((out/'manifest.json').read_text())
    rows=[]
    for p in manifest['plan']:
        path=out/'rows'/f"{p['row_index']:05d}.json"
        if not path.exists(): raise RuntimeError(f'Missing row: {path}')
        row=json.loads(path.read_text())
        if row['row_index'] != p['row_index'] or row['split'] != p['split'] or row['region_indices'] != p['region_indices']:
            raise RuntimeError(f'Manifest mismatch: {path}')
        rows.append(row)
    calibration=[r for r in rows if r['split']=='calibration']
    heldout=[r for r in rows if r['split']=='evaluation']
    assert len(calibration)==32 and len(heldout)==8
    scores=np.mean([arrays(r)[:,:,r['region_indices']].sum(axis=-1) for r in calibration],axis=0)
    ranking=np.argsort(-scores.reshape(-1),kind='stable')
    groups={'all_128':np.arange(128),'top_8':ranking[:8],'top_64':ranking[:64]}
    expert=[{'rank':rank+1,'layer':LAYERS[int(index)//16],'head':int(index)%16,
             'mean_region_attention_mass':float(scores.flat[index])} for rank,index in enumerate(ranking)]
    (out/'expert_heads.json').write_text(json.dumps(expert,indent=2)+'\n')
    with (out/'expert_heads.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=expert[0].keys());w.writeheader();w.writerows(expert)

    # The source has 32 blocks, but only eight have standard softmax attention.
    # The absent rows remain masked, never silently represented as zero.
    maxima=np.mean([arrays(r).max(axis=-1) for r in heldout],axis=0)
    matrix=np.full((32,16),np.nan)
    for layer,v in zip(LAYERS,maxima): matrix[layer]=v
    relative=matrix/np.nanmax(matrix) if np.nanmax(matrix)>0 else matrix
    cmap=plt.get_cmap('magma').copy();cmap.set_bad('#d8d8d8')
    fig,axes=plt.subplots(1,2,figsize=(12,10),layout='constrained')
    for ax,data,title,vmax in [(axes[0],matrix,'Raw attention probability',1),
                                (axes[1],relative,'Relative to largest cell',1)]:
        plot=ax.imshow(data,origin='lower',aspect='auto',cmap=cmap,vmin=0,vmax=vmax,interpolation='nearest')
        ax.set_title(title);ax.set_xlabel('Attention head');ax.set_ylabel('Decoder layer')
        ax.set_yticks(range(0,32,2));ax.set_xticks(range(0,16,2));fig.colorbar(plot,ax=ax,shrink=.7)
    fig.suptitle('VLI Figure 3 adaptation: max visual-token attention, mean of 8 held-out images\nGray = linear-attention layer (not measured)')
    fig.savefig(out/'figure3_layer_head.png',dpi=170);plt.close(fig)
    np.save(out/'figure3_max_attention_raw.npy',matrix)

    reports=[]
    for row in heldout:
        data=arrays(row);h,w=row['grid'];region=row['region_indices']
        original=Image.open(ROOT/'datasets/SpinBench'/row['image']).convert('RGB')
        fig,axes=plt.subplots(1,4,figsize=(16,4.8),layout='constrained')
        axes[0].imshow(original);axes[0].set_title('Original image')
        entry={'row_index':row['row_index'],'scene':row['scene'],'prediction':row['prediction'],
               'answer':row['answer'],'js_nats':row['grounded_ungrounded_js_nats'],'conditions':{}}
        for ax,(name,heads) in zip(axes[1:],groups.items()):
            values,m=metrics(data,heads,region);entry['conditions'][name]=m
            grid=values.reshape(h,w)
            ax.imshow(original)
            overlay=ax.imshow(grid,extent=(0,original.width,original.height,0),
                              cmap='magma',alpha=.64,interpolation='nearest',
                              norm=Normalize(vmin=0,vmax=float(grid.max())))
            ax.set_title(f"{name}: box mass {m['region_mass']:.2f}\n40% energy: {m['selected']}/{m['tokens']} tokens")
            fig.colorbar(overlay,ax=ax,shrink=.6,label='Normalised attention')
        for ax in axes:ax.set_axis_off()
        fig.suptitle(f"Row {row['row_index']}  |  answer {row['answer']}  |  prediction {row['prediction']}  |  JS {row['grounded_ungrounded_js_nats']:.3f} nats\n"
                     'Each overlay has its own colour scale; regions are from automatic localization')
        fig.savefig(out/f"row_{row['row_index']:05d}_attention.png",dpi=160);plt.close(fig)
        reports.append(entry)

    summary={'calibration_count':len(calibration),'evaluation_count':len(heldout),
             'figure3_max_attention':{'min':float(np.nanmin(matrix)),'max':float(np.nanmax(matrix))},
             'top8':expert[:8],'conditions':{},'rows':reports}
    for name in groups:
        items=[r['conditions'][name] for r in reports]
        keys=['region_mass','region_fraction','selected_fraction','selected_region_precision','region_recall','mask_iou']
        summary['conditions'][name]={k:float(np.mean([m[k] for m in items])) for k in keys}
    validations=[v['validation'] for r in rows for v in r['layers'].values() if 'validation' in v]
    summary['attention_validation']=validations
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary['conditions'],indent=2),flush=True)
    print('created figure3_layer_head.png and',len(heldout),'image overlays',flush=True)


if __name__=='__main__':main()
