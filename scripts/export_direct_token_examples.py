"""Export two deterministic illustrative spatial token maps for CPU plotting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/direct-token-selector-20261116'


def main():
    d=np.load(OUT/'features.npz');base=d['base'];y=d['y']
    pred=np.load(OUT/'sign-oof.npy');mass=np.load(OUT/'mass_weighted-oof.npy')
    rows=json.loads((OUT/'questions.json').read_text())
    pilot=set(json.loads((ROOT/'results/layer-readout-ig-mask-validation-20261116/manifest.json').read_text())['indices'])
    examples=[]
    for correct in (False,True):
        eligible=[r for r in rows if r['row_index'] in pilot and r['model_candidate_correct']==correct]
        row=min(eligible,key=lambda r:hashlib.sha256(f'direct-token-example:{r["row_index"]}'.encode()).digest())
        image=row['images'][0];sl=slice(image['start'],image['end']);index=row['row_index']
        saved=torch.load(ROOT/f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt',map_location='cpu',weights_only=True)[0]
        grid=saved['image_grid_thw'];assert grid[0]==1
        h,w=grid[1]//2,grid[2]//2;assert h*w==image['end']-image['start']
        examples.append(dict(row_index=index,model_candidate_correct=correct,
            image_path=str(Path('/home/jingyue/icml2027/datasets/SpinBench')/image['image_path']),grid=[h,w],
            masks={name:np.asarray(v).astype(int).tolist() for name,v in dict(gold=y[sl],model=base[sl,0]>0,
                exact_core=base[sl,3]==1,direct=pred[sl]>.5,direct_mass=mass[sl]>.5).items()}))
    (OUT/'token_examples.json').write_text(json.dumps(dict(selection='One original-wrong and one original-correct question from fixed 256 pilot, chosen by fixed hash independent of token classifier success; first image only. Illustrations, not representative performance estimates.',examples=examples),indent=2)+'\n')


if __name__=='__main__':main()
