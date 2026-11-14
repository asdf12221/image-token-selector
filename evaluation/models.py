"""Native model adapters. Multi-GPU means splitting weights, not replication."""
import copy
import importlib.util
import os
from pathlib import Path
import sys

from .protocols import ROOT, THIRD


class Cambrian:
    def __init__(self):
        import torch
        import transformers
        if transformers.__version__ != '4.39.2':
            raise RuntimeError('Use .venv-cambrians-official for the released Cambrian implementation')
        sys.path.insert(0,str(THIRD/'cambrian-s'))
        from cambrian.model.language_model.cambrian_qwen2 import CambrianQwenForCausalLM,CambrianQwenConfig
        from transformers import AutoTokenizer
        from cambrian.conversation import conv_templates
        from cambrian.mm_utils import process_images, tokenizer_image_token
        from cambrian.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN,DEFAULT_IMAGE_PATCH_TOKEN,DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN
        spec=importlib.util.spec_from_file_location('cambrian_official_video',THIRD/'cambrian-s/lmms-eval/lmms_eval/models/simple/cambrians.py')
        # Reuse video helpers without importing the old lmms-eval model registry.
        import ast,types
        source=spec.origin
        tree=ast.parse(Path(source).read_text())
        fn=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'process_video_with_decord','process_videos'}]
        from decord import VideoReader,cpu
        from PIL import Image
        import numpy as np
        from cambrian.mm_utils import expand2square
        namespace=dict(torch=torch,VideoReader=VideoReader,cpu=cpu,Image=Image,np=np,expand2square=expand2square)
        exec(compile(ast.Module(body=fn,type_ignores=[]),source,'exec'),namespace)
        self.process_videos=namespace['process_videos']
        self.torch=torch; self.conv_templates=conv_templates
        self.process_images=process_images; self.tokenizer_image_token=tokenizer_image_token
        self.image_index=IMAGE_TOKEN_INDEX; self.image_token=DEFAULT_IMAGE_TOKEN
        n=torch.cuda.device_count()
        checkpoint=str(ROOT/'models/Cambrian-S-7B')
        config=CambrianQwenConfig.from_pretrained(checkpoint)
        language_start=1 if n>1 else 0
        language_devices=max(1,n-1)
        mapping={'model.embed_tokens':language_start,'model.image_newline':language_start,'model.mm_projector':language_start,
                 'model.norm':n-1,'lm_head':n-1}
        for i in range(config.num_hidden_layers):
            mapping[f'model.layers.{i}']=language_start+min(language_devices-1,i*language_devices//config.num_hidden_layers)
        # Same classes, tokenizer and weights as the official builder. Vision
        # must use its own map: the released builder passes the text map into
        # the vision loader, then moves its weights without moving its hooks.
        self.tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=False)
        self.model=CambrianQwenForCausalLM.from_pretrained(
            checkpoint,low_cpu_mem_usage=True,torch_dtype=torch.float16,
            device_map=mapping if n>1 else {'':0})
        if getattr(config,'mm_use_im_patch_token',True):
            self.tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN],special_tokens=True)
        if getattr(config,'mm_use_im_start_end',False):
            self.tokenizer.add_tokens([DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN],special_tokens=True)
        self.model.resize_token_embeddings(len(self.tokenizer))
        towers=self.model.get_vision_tower_aux_list()
        for tower in towers:
            if not tower.is_loaded: tower.load_model(device_map={'':0})
            tower.to(device='cuda:0',dtype=torch.float16)
        self.processors=[tower.image_processor for tower in towers]
        self.model.eval()
        c=self.model.config
        c.video_max_frames=128; c.video_fps=1; c.video_force_sample=False
        c.add_time_instruction=False; c.miv_token_len=64; c.si_token_len=729
        c.image_aspect_ratio='anyres'; c.anyres_max_subimages=9
        if c.rope_theta!=1000000.0: raise RuntimeError(f'Checkpoint RoPE changed: {c.rope_theta}')
        self.device=self.model.get_input_embeddings().weight.device
        # Reserve GPU 0 for the full-resolution vision encoder when sharding.
        # The official multimodal projector expects features beside embeddings.
        self.vision_hooks=[tower.register_forward_hook(
            lambda layer,args,output:output.to(self.device)) for tower in towers]
        # Pure inference optimization: generation only consumes last-position
        # logits. Preserve all hidden states/KV entries; omit unused head logits.
        self.head_hook=self.model.lm_head.register_forward_pre_hook(
            lambda layer,args:(args[0][:,-1:,:],))
        self.metadata={'transformers':transformers.__version__,'torch':torch.__version__,
                       'device_map':getattr(self.model,'hf_device_map',{'':str(self.device)}),
                       'frames':128,'video_fps':1,'video_force_sample':False,
                       'miv_token_len':64,'si_token_len':729,'dtype':'float16',
                       'conv_template':'qwen_2','rope_theta':c.rope_theta,
                       'last_position_head_only':True,'quantization':None}
        self.metadata['vision_device']='cuda:0'
        self._video_prepared=None
        self._video_features=None
        self._current_video=None
        original_encode=self.model.encode_images
        def encode_with_last_video_cache(images):
            if self._current_video is not None:
                if self._video_features is not None and self._video_features[0]==self._current_video:
                    return self._video_features[1]
                features=original_encode(images)
                self._video_features=(self._current_video,features)
                return features
            return original_encode(images)
        self.model.encode_images=encode_with_last_video_cache
        self.metadata['last_video_feature_cache']=True
        print('MODEL_CONFIG',self.metadata,flush=True)

    def generate(self,spec,budget):
        torch=self.torch
        content=spec['content']; visuals=[]; parts=[]
        for part in content:
            if part['type']=='text': parts.append(part['text'])
            elif part['type']=='image':
                visuals.append(part['image']); parts.append(self.image_token+'\n')
            elif part['type']=='video':
                visuals.append(part['video']); parts.append(self.image_token+'\n')
        cfg=copy.deepcopy(self.model.config)
        cfg.image_aspect_ratio='anyres'
        if any(isinstance(x,str) for x in visuals):
            self._current_video=tuple(visuals)
            if self._video_prepared is not None and self._video_prepared[0]==self._current_video:
                tensors,sizes=self._video_prepared[1:]
            else:
                tensors,sizes,_=self.process_videos(visuals,self.processors,cfg,num_threads=1)
                self._video_prepared=(self._current_video,tensors,sizes)
        else:
            self._current_video=None
            tensors,sizes=self.process_images(visuals,self.processors,cfg,use_pad=len(visuals)>1)
        conv=self.conv_templates['qwen_2'].copy()
        if spec.get('system'): conv.system=spec['system']
        prompt=''.join(parts)
        conv.append_message(conv.roles[0],prompt); conv.append_message(conv.roles[1],None)
        ids=self.tokenizer_image_token(conv.get_prompt(),self.tokenizer,self.image_index,return_tensors='pt').unsqueeze(0).to(self.device)
        tensors=[t.to(self.device,dtype=torch.float16) for t in tensors]
        with torch.inference_mode():
            output=self.model.generate(inputs=ids,images=tensors,image_sizes=sizes,
                                       use_cache=True,do_sample=False,temperature=0,top_p=1.0,num_beams=1,
                                       max_new_tokens=budget)
        prediction=self.tokenizer.batch_decode(output,skip_special_tokens=True)[0].strip()
        tokens=int(output.shape[-1])
        del tensors,ids,output
        return prediction,{'generated_tokens':tokens,'budget_exhausted':tokens>=budget}


class Qwen:
    def __init__(self):
        import torch,transformers
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        self.torch=torch; self.process_vision_info=process_vision_info
        n=torch.cuda.device_count()
        kwargs={'max_memory':{i:'12GiB' for i in range(n)}} if n>1 else {}
        self.model=Qwen3_5ForConditionalGeneration.from_pretrained(
            str(ROOT/'models/Qwen3.5-9B'),dtype=torch.bfloat16,
            device_map='balanced' if n>1 else 'cuda:0',attn_implementation='sdpa',
            local_files_only=True,**kwargs).eval()
        self.shuffle_llm_input_tokens = os.getenv('SHUFFLE_LLM_INPUT_TOKENS', '0') == '1'
        if self.shuffle_llm_input_tokens:
            # Shuffle the complete prefill embedding sequence immediately
            # before it enters the language model. This is after vision
            # encoding, so it perturbs LLM input-token order rather than
            # patch order inside the visual encoder.
            import types
            original_lm_forward = self.model.model.language_model.forward
            generator = torch.Generator(device='cpu')
            generator.manual_seed(int(os.getenv('SHUFFLE_LLM_INPUT_TOKENS_SEED', '20261101')))
            def shuffled_lm_forward(this, *args, **kwargs):
                embeds = kwargs.get('inputs_embeds')
                # Generation implementations may pass an empty DynamicCache
                # even on the first prefill call, so do not key this on
                # past_key_values. Decode steps have no full inputs_embeds or
                # have sequence length 1 and are left untouched.
                if embeds is not None and embeds.ndim == 3 and embeds.shape[1] > 1:
                    perm = torch.randperm(embeds.shape[1], generator=generator).to(embeds.device)
                    kwargs['inputs_embeds'] = embeds.index_select(1, perm)
                return original_lm_forward(*args, **kwargs)
            self.model.model.language_model.forward = types.MethodType(
                shuffled_lm_forward, self.model.model.language_model)
        self.shuffle_image_patch_tokens = os.getenv('SHUFFLE_IMAGE_PATCH_TOKENS', '0') == '1'
        if self.shuffle_image_patch_tokens:
            import types
            original_get_image_features = self.model.model.get_image_features
            generator = torch.Generator(device='cpu')
            generator.manual_seed(int(os.getenv('SHUFFLE_IMAGE_PATCH_TOKENS_SEED', '20261101')))
            def shuffled_patch_features(this, pixel_values, image_grid_thw=None, **kwargs):
                output = original_get_image_features(pixel_values, image_grid_thw, **kwargs)
                shuffled = []
                for features in output.pooler_output:
                    perm = torch.randperm(features.shape[0], generator=generator).to(features.device)
                    shuffled.append(features.index_select(0, perm))
                output.pooler_output = tuple(shuffled)
                return output
            self.model.model.get_image_features = types.MethodType(
                shuffled_patch_features, self.model.model)
        self.processor=AutoProcessor.from_pretrained(str(ROOT/'models/Qwen3.5-9B'),local_files_only=True)
        self.device=self.model.get_input_embeddings().weight.device
        self.metadata={'transformers':transformers.__version__,'torch':torch.__version__,
                       'device_map':getattr(self.model,'hf_device_map',{'':str(self.device)}),
                       'enable_thinking':False,'dtype':'bfloat16','attention':'sdpa',
                       'shuffle_llm_input_tokens':self.shuffle_llm_input_tokens,
                       'shuffle_image_patch_tokens':self.shuffle_image_patch_tokens,
                       'image_processor':self.processor.image_processor.to_dict(),
                       'frames':128,'quantization':None}
        print('MODEL_CONFIG',self.metadata,flush=True)

    def generate(self,spec,budget):
        torch=self.torch
        content=[]
        for part in spec['content']:
            part=dict(part)
            if part['type']=='video':
                part.update(nframes=128,min_pixels=65536,max_pixels=131072,total_pixels=128*131072)
            content.append(part)
        messages=[]
        if spec.get('system'): messages.append({'role':'system','content':spec['system']})
        messages.append({'role':'user','content':content})
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        imgs,vids,kwargs=self.process_vision_info(messages,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
        metadata=None
        if vids is not None: vids,metadata=map(list,zip(*vids))
        inputs=self.processor(text=[prompt],images=imgs,videos=vids,video_metadata=metadata,
                              do_resize=False,return_tensors='pt',**kwargs).to(self.device)
        with torch.inference_mode():
            outputs=self.model.generate(**inputs,max_new_tokens=budget,do_sample=False,use_cache=True)
        tokens=outputs[:,inputs.input_ids.shape[-1]:]
        prediction=self.processor.batch_decode(tokens,skip_special_tokens=True)[0].strip()
        info={'generated_tokens':int(tokens.shape[-1]),'input_tokens':int(inputs.input_ids.shape[-1]),
              'budget_exhausted':int(tokens.shape[-1])>=budget}
        del inputs,outputs,tokens,imgs,vids
        return prediction,info
