from contextlib import nullcontext
from paired_visual_flow import block_low
from paired_answer import read_answer
import torch
import transformers
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
from torchvision import transforms
import run_multimodel_reordered_pre_ig as base

def load(name):
    torch.set_num_threads(3)
    path = base.RESOURCE / 'models' / name
    intern = name.startswith('InternVL')
    mini = name.startswith('MiniCPM')
    llava = name.startswith('LLaVA')
    custom = intern or mini or llava
    factory = AutoModelForCausalLM if llava else AutoModel if custom else AutoModelForImageTextToText
    extra = {"disable_mmap":True} if transformers.__version__.startswith("5.") else {}
    model = factory.from_pretrained(
        path, trust_remote_code=custom, local_files_only=True, device_map='cuda:0',
        torch_dtype=torch.bfloat16, **extra, **({'attn_implementation':'eager'} if name.startswith('gemma') else {}),
    ).eval().requires_grad_(False)
    processor = None if intern else AutoProcessor.from_pretrained(
        path, trust_remote_code=custom, local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True) if intern else processor.tokenizer

    def prepare(spec):
        content = spec['content']
        images = [part['image'].convert('RGB') for part in content if part['type'] == 'image']
        system = spec.get('system') or ''
        if intern:
            image_size = model.config.force_image_size or model.config.vision_config.image_size
            transform = transforms.Compose([
                transforms.Resize((image_size,image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(), transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
            ])
            marker = '<img>'+'<IMG_CONTEXT>'*model.num_image_token+'</img>'
            text = '\n'.join(marker if part['type']=='image' else part['text'] for part in content)
            template = model.conv_template.copy()
            if system:
                template.system_message = system
            template.append_message(template.roles[0], text)
            template.append_message(template.roles[1], None)
            feed = tok(template.get_prompt(), return_tensors='pt').to(model.device)
            model.img_context_token_id = tok.convert_tokens_to_ids('<IMG_CONTEXT>')
            feed['pixel_values'] = torch.stack([transform(img) for img in images]).to(model.device, dtype=model.dtype)
            assert (feed.input_ids == model.img_context_token_id).sum().item() == len(images)*model.num_image_token
            return feed, [model.num_image_token]*len(images)
        if mini:
            text = '\n'.join('(<image>./</image>)' if part['type']=='image' else part['text'] for part in content)
            messages = ([dict(role='system', content=system)] if system else []) + [dict(role='user',content=text)]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            feed = processor([prompt],[images],max_slice_nums=1,return_tensors='pt').to(model.device)
            return feed, feed['tgt_sizes'][0].prod(dim=-1).tolist()
        content = ([dict(type='text',text=system+'\n')] if system else []) + list(content)
        prompt = processor.apply_chat_template([dict(role='user',content=content)], tokenize=False, add_generation_prompt=True)
        feed = processor(text=[prompt],images=images,return_tensors='pt').to(model.device,dtype=model.dtype)
        if llava:
            lengths = feed['image_grid_thw'].prod(dim=-1).tolist()
        else:
            kernel = model.config.vision_config.pooling_kernel_size
            lengths = ((feed['image_position_ids'] != -1).all(-1).sum(-1)//(kernel**2)).tolist()
        return feed, lengths

    model.experiment_family = 'intern' if intern else 'mini' if mini else 'llava' if llava else 'gemma'
    return model, tok, prepare

def measure(model, tok, prepare, task, row, i, flow=False, post=False):
    new, order, letters, gold, image_order, options = base.choices(task,row,i)
    original, lengths = prepare(base.p.sample(task,row))
    moved, moved_lengths = prepare(base.p.sample(task,new))
    image_order = list(range(len(lengths))) if image_order is None else image_order
    assert moved_lengths == [lengths[j] for j in image_order], (lengths,moved_lengths,image_order)
    family = model.experiment_family
    if family == 'intern':
        module = model.mlp1
    elif family == 'mini':
        module = model.resampler
    elif family == 'llava':
        module = model.model.visual.merger
    else:
        module = model.model.embed_vision

    if post:
        from projector_output import ProjectorOutput
        module = ProjectorOutput(module)

    def split(x, sizes):
        if family == 'mini':
            assert x.ndim == 3 and len(x) == len(sizes)
            return tuple(part[:n] for part,n in zip(x,sizes,strict=True))
        return tuple(x.reshape(-1, x.shape[-1]).split(sizes))

    def forward(feed, generate=False):
        if family == 'mini':
            embeds, _ = model.get_vllm_embedding(feed)
            if generate:
                return model._decode(embeds,tok,feed.attention_mask,do_sample=False,max_new_tokens=256,use_cache=True)[0]
            return model.llm(inputs_embeds=embeds,attention_mask=feed.attention_mask,use_cache=False,logits_to_keep=1).logits
        if family == 'intern':
            vision = model.extract_feature(feed.pixel_values).flatten(0,1)
            ids = feed.input_ids
            selected = ids == model.img_context_token_id
            assert selected.sum().item() == len(vision)
            embeds = model.language_model.get_input_embeddings()(ids).clone()
            embeds[selected] = vision.to(embeds)
            if generate:
                return model.language_model.generate(inputs_embeds=embeds,attention_mask=feed.attention_mask,
                    eos_token_id=tok.convert_tokens_to_ids(model.conv_template.sep.strip()),
                    do_sample=False,max_new_tokens=256,use_cache=True)[0]
            return model.language_model(inputs_embeds=embeds,attention_mask=feed.attention_mask,
                use_cache=False,logits_to_keep=1).logits
        if generate:
            return model.generate(**feed,do_sample=False,max_new_tokens=256,use_cache=True)[0,feed.input_ids.shape[1]:]
        if family == "llava":
            return model(**feed,use_cache=False).logits
        return model(**feed,use_cache=False,logits_to_keep=1).logits

    def run(feed, sizes, replacement=None, generate=False):
        captured = []
        def apply(_, args, kwargs):
            x = args[0] if args else kwargs['inputs_embeds']
            captured.append(split(x.detach(),sizes))
            if replacement is None:
                return
            if family == 'mini':
                value = torch.stack([torch.cat((part,padded[len(part):]),dim=0)
                    for part,padded in zip(replacement,x,strict=True)])
            else:
                value = torch.cat(replacement).reshape_as(x)
            value = value.to(x)
            if args:
                return (value,*args[1:]),kwargs
            return args,{**kwargs,'inputs_embeds':value}
        hook = module.register_forward_pre_hook(apply,with_kwargs=True)
        try:
            out = forward(feed,generate)
        finally:
            hook.remove()
        (patches,) = captured
        return out,patches

    with torch.no_grad():
        logits, patches = run(original,lengths)
    target, = tok.encode(gold,add_special_tokens=False)
    def objective(parts):
        logits, _ = run(original,lengths,parts)
        return logits[0,-1,target].float()
    with torch.no_grad():
        torch.testing.assert_close(objective(patches),logits[0,-1,target].float())
    with base.activation_offload():
        scores,_ = base.integrated_gradients(patches,objective,steps=1)
    keep = [base.top_token_indices(score,50).tolist() for score in scores]
    replaced = None if flow else base.retain_indices(patches,keep)[0]
    correct = letters[order.index(letters.index(gold))]
    answers = {}
    for label,changed in [('full',None),(('flow',None) if flow else (('post_mean' if post else 'mean'),[replaced[j] for j in image_order]))]:
        with torch.no_grad():
            with (block_low(model,moved,scores,image_order) if label=='flow' else nullcontext()) as blocked:
                tokens, native = run(moved,moved_lengths,changed,generate=True)
        for actual,j in zip(native,image_order,strict=True):
            torch.testing.assert_close(actual,patches[j],atol=.03,rtol=.01)
        text = tok.decode(tokens.tolist(),skip_special_tokens=True).strip()
        letter,_ = base.explicit_terminal_letter(text)
        match = letter
        if letter is None and options and len(tokens)<256:
            norm = base.blink.norm
            candidates = [k for k,v in zip(letters,options,strict=True)
                if norm(text) in {norm(v),norm(f'{k}. {v}'),norm(f'({k}) {v}'),norm(f'{k}) {v}')}]
            if len(candidates)==1:
                match = candidates[0]
        if flow or post:
            match = read_answer(text,len(tokens)>=256,letters,options)
        answers[label] = dict(prediction=text,letter=letter,exact_letter=match,
            strict_correct=letter==correct,exact_correct=match==correct,truncated=len(tokens)>=256)
    if flow:
        answers['flow']['blocked_indices_per_moved_image'] = blocked
    return dict(row=i,gold=gold,permutation=order,reordered_gold=correct,
        kept_counts=list(map(len,keep)),patches=lengths,conditions=answers)

if __name__ == '__main__':
    base.load = load
    base.measure = measure
    base.main()
