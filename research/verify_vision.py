"""Compare real checkpoint vision and processor against the pinned upstream PyTorch implementation."""
import sys,json,time,gc
from pathlib import Path
import torch,numpy as np
from PIL import Image
import mlx.core as mx
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'research/upstream'))
from ming_layer.vision import VisionEncoder,preprocess
from qwen2_5_vit import Qwen2_5_VisionTransformer,Qwen2_5_VLVisionConfig,Qwen2_5_VisionRotaryEmbedding
from image_processing_bailingmm2 import BailingMM2ImageProcessor
from bailingmm_utils import fetch_image
c=json.loads((ROOT/'research/config/mllm/config.json').read_text())
p=json.loads((ROOT/'research/config/mllm/preprocessor_config.json').read_text())
im=Image.open(ROOT.parent/'living-illustration/assets/original.png')
x,g=preprocess(im,p)
proc=BailingMM2ImageProcessor(**p)
r=proc(images=[fetch_image({'image':im})],return_tensors='pt')
t=r['pixel_values'].numpy()
assert np.array_equal(x,t) and list(g)==r['image_grid_thw'].tolist()[0]
m=VisionEncoder.load(ROOT/'weights/vision.safetensors',c)
mx.reset_peak_memory();start=time.monotonic()
a=m(mx.array(x),g);mx.eval(a)
full=dict(shape=list(a.shape),grid=list(g),seconds=time.monotonic()-start,peak_gib=mx.get_peak_memory()/2**30,finite=bool(mx.all(mx.isfinite(a)).item()))
mx.save_safetensors(str(ROOT/'weights/cafe-vision.safetensors'),{'image_embeds':a})
del m,a;gc.collect();mx.clear_cache()
small=dict(p,min_pixels=112*140,max_pixels=112*140)
x,g=preprocess(im.resize((140,112)),small)
m=VisionEncoder.load(ROOT/'weights/vision.safetensors',c,dtype=mx.float32)
a=m(mx.array(x),g);mx.eval(a);a=np.asarray(a);del m;gc.collect();mx.clear_cache()
torch.set_num_threads(4)
cfg=Qwen2_5_VLVisionConfig(**c['vision_config']);cfg._attn_implementation='sdpa'
with torch.device('meta'):m=Qwen2_5_VisionTransformer(cfg)
m.rotary_pos_emb=Qwen2_5_VisionRotaryEmbedding(cfg.hidden_size//cfg.num_heads//2)
w=load_file(str(ROOT/'weights/vision.safetensors'),device='cpu')
m.load_state_dict({k[7:]:v.float() for k,v in w.items() if k.startswith('vision.')},strict=True,assign=True)
m.eval()
with torch.inference_mode():
 y=m(torch.from_numpy(x),grid_thw=torch.tensor([g]));y=torch.nn.functional.linear(y,w['linear_proj.0.weight'].float(),w['linear_proj.0.bias'].float());y=torch.nn.functional.gelu(y);y=torch.nn.functional.linear(y,w['linear_proj.2.weight'].float(),w['linear_proj.2.bias'].float());y=torch.nn.functional.normalize(y,dim=-1);b=y.numpy()
parity=dict(shape=list(a.shape),mean_absolute_error=float(np.abs(a-b).mean()),max_absolute_error=float(np.abs(a-b).max()),mean_cosine=float(np.sum(a*b,axis=-1).mean()))
report=dict(preprocessor_exact=True,full_image=full,fp32_torch_parity=parity)
print(json.dumps(report,indent=2),flush=True)
assert parity['mean_cosine']>.9999 and parity['mean_absolute_error']<1e-4
(ROOT/'research/vision-smoke.json').write_text(json.dumps(report,indent=2)+'\n')
