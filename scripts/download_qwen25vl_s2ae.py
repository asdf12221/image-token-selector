"""Download and SHA-256 verify published Qwen2.5-VL-7B S2AE adapter checkpoints."""
import hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'models/SAE-Qwen2.5-VL-7B-Instruct-S2AE';OUT.mkdir(parents=True,exist_ok=True)
os.environ['HF_ENDPOINT']='https://hf-mirror.com';os.environ['HF_HUB_DISABLE_XET']='1';os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120';os.environ['HF_HUB_ETAG_TIMEOUT']='30'
from huggingface_hub import hf_hub_download
REPOS={5:('955999a5dd65effdb4ff1924896ed55061eea5b7','b089e5fa57454540abd65f3fe3354eeb77db667b457a46331f38b4ee72a109f2',1644404288),10:('6008037b93a72aa69eb8a95ee787d28137421d97','cb583893ad5de007131ac3854fbb8c1750ac350dd33613e909fb644248a3cddd',1644404296),15:('76f8e852c83bf048c5614429741d5dde1a959f24','c0ade1ade10677df246226e770307de817e05d11ff7413573854ab2ea63ca41e',1644404296),20:('4d11ba92afd7c0a46494e2cddf971c798e9818a6','61d726cfec066ea0534397f90bca9167330552f4269c7320cac318a45c5ac05c',1644404296)}
CONFIG_BLOBS={5:'a14feaafe1135dcb0fe39457b5c5068fc51cb3d5',10:'b640a087ae8d9f34adf6dad86f7b347e7125ef10',15:'63d8f83e66da4f4919b9368bf3f92239f69f6805',20:'e46794a4df089698ec03a427516ff8bc6838ec15'}
def write(p,d):
 p=p.with_suffix('.tmp');p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');p.replace(p.with_suffix('.json'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()
def main():
 manifest={'source':'liaoweiduo/sae-qwen25vl7b-l{layer}-step2000','endpoint':'https://hf-mirror.com','base_model':'Qwen/Qwen2.5-VL-7B-Instruct','checkpoints':{str(k):dict(revision=v[0],sha256=v[1],size=v[2]) for k,v in REPOS.items()}}
 write(OUT/'download_manifest.json',manifest);completed=[]
 for layer,(revision,expected,size) in REPOS.items():
  repo=f'liaoweiduo/sae-qwen25vl7b-l{layer}-step2000';dest=OUT/f'layer{layer:02d}';dest.mkdir(exist_ok=True)
  marker=dest/'verification.json';weight=dest/'adapter_model.safetensors'
  if marker.exists() and weight.exists():
   saved=json.loads(marker.read_text());st=weight.stat()
   if saved.get('sha256')==expected and saved.get('size')==size==st.st_size and saved.get('mtime_ns')==st.st_mtime_ns:
    completed.append(layer);print(f'layer={layer} previous SHA256 verification remains valid',flush=True);continue
  for filename in ('adapter_config.json','adapter_model.safetensors'):
   local=dest/filename
   if filename=='adapter_config.json' and local.exists():
    data=local.read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    assert blob==CONFIG_BLOBS[layer],f'config blob mismatch for layer {layer}'
    continue
   while True:
    write(OUT/'download_status.json',dict(status='downloading',layer=layer,file=filename,completed=completed,updated_at=time.strftime('%F %T')))
    try:
     path=Path(hf_hub_download(repo_id=repo,filename=filename,revision=revision,local_dir=str(dest)))
     if filename=='adapter_model.safetensors':
      write(OUT/'download_status.json',dict(status='verifying_sha256',layer=layer,completed=completed,updated_at=time.strftime('%F %T')))
      if path.stat().st_size!=size or sha(path)!=expected:raise RuntimeError('weight size or SHA256 mismatch; refusing silent reuse')
      st=path.stat();write(marker,dict(layer=layer,sha256=expected,size=st.st_size,mtime_ns=st.st_mtime_ns,verified_at=time.strftime('%F %T')))
     break
    except Exception as e:
     write(OUT/'download_status.json',dict(status='retrying',layer=layer,file=filename,completed=completed,error=repr(e),updated_at=time.strftime('%F %T')))
     print(f'layer={layer} file={filename} retry={e!r}',flush=True);time.sleep(60)
  completed.append(layer);print(f'layer={layer} complete and SHA256 verified',flush=True)
 write(OUT/'download_status.json',dict(status='complete',completed=completed,updated_at=time.strftime('%F %T')))
if __name__=='__main__':main()
