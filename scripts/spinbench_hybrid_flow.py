"""SpinBench ablation for Qwen3.5's full attention and gated delta layers."""
import argparse
import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import run_multimodel_reordered_pre_ig as base
import paired_visual_flow as flow
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

@contextmanager
def linear_flow(model, visual, blocked):
    # For fixed Q/K/decay/beta the delta recurrence is linear in V. Compute
    # full visual outputs and a second state omitting the selected V writes.
    # Only the text branch's final state is needed during text-only decoding.
    kernel = qwen.torch_chunk_gated_delta_rule
    expected = model.config.text_config.layer_types.count('linear_attention')
    calls = 0
    def split_reads(query,key,value,*args,**kwargs):
        nonlocal calls
        assert query.shape[:2] == (1,len(visual))
        assert kwargs.get('initial_state') is None and kwargs['output_final_state']
        native,_ = kernel(query,key,value,*args,**{**kwargs,'output_final_state':False})
        filtered_value = value.clone()
        filtered_value[:,blocked] = 0
        filtered,state = kernel(query,key,filtered_value,*args,**kwargs)
        calls += 1
        assert state is not None and torch.isfinite(filtered).all()
        return torch.where(visual[None,:,None,None],native,filtered),state
    with patch.object(qwen,'torch_chunk_gated_delta_rule',split_reads):
        yield
    assert calls == expected, (calls,expected)

def intervention(mode,reference,model,feed,scores,order):
    @contextmanager
    def apply():
        _,image_id = flow.decoder(model)
        visual = feed.input_ids[0]==image_id
        groups = flow.group_scores(model,scores)
        slots = visual.nonzero().flatten().split([len(groups[j]) for j in order])
        low = [groups[j].argsort(descending=True,stable=True)[len(groups[j])//2:] for j in order]
        if reference is not None:
            low = [torch.tensor(x,device=visual.device) for x in reference]
        assert len(low)==len(slots)
        for col,idx in zip(slots,low):
            assert len(idx)==(len(col)+1)//2 and len(idx.unique())==len(idx)
            assert idx.min()>=0 and idx.max()<len(col)
        columns = torch.cat([s[i] for s,i in zip(slots,low,strict=True)])
        indices = [i.tolist() for i in low]
        with ExitStack() as stack:
            if mode in ('full_attention','both'):
                assert stack.enter_context(flow.block_low(model,feed,scores,order,reference))==indices
            if mode in ('linear_attention','both'):
                stack.enter_context(linear_flow(model,visual,columns))
            yield indices
    return apply()

if __name__ == '__main__':
    from functools import partial
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--scope',required=True,choices=['full_attention','linear_attention','both'])
    args,remaining=parser.parse_known_args()
    sys.argv[1:]=remaining
    base.TASKS=('spinbench',)
    original=base.measure
    def measure(*a):
        import time
        reference=None
        if args.scope!='full_attention':
            task,i=a[-3],a[-1]
            source=Path('results/spinbench-q35-hybrid/full_attention/Qwen3.5-9B/scores')/task/f'{i:05d}.json'
            while not source.exists():
                time.sleep(2)
            previous=json.loads(source.read_text())
            reference=previous['conditions']['flow']['blocked_indices_per_moved_image']
        base.block_low=partial(intervention,args.scope,reference)
        row=original(*a,flow=True)
        if reference is not None:
            assert previous['permutation']==row['permutation'] and previous['reordered_gold']==row['reordered_gold']
        row['scope']=args.scope
        return row
    base.measure=measure
    base.main()
