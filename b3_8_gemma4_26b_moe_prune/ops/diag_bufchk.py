import sys,torch
sys.path.insert(0,r"D:\APPS\AI-infra-study\b3_8_gemma4_26b_moe_prune")
import moe_common as C
from pathlib import Path
from transformers.models.gemma4 import modeling_gemma4 as M
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
ck=Path(r"D:\APPS\AI-infra-study\infra\scaleway-train\results\moegemma4\klqat\K24\pruned")
_,tc=C.read_config(ck); cfg=Gemma4TextConfig.from_dict(dict(tc)); cfg.num_hidden_layers=6; cfg.layer_types=cfg.layer_types[:6]
def build(dt):
    prev=torch.get_default_dtype(); torch.set_default_dtype(dt)
    try: m=M.Gemma4ForCausalLM(cfg)
    finally: torch.set_default_dtype(prev)
    return m
a=build(torch.bfloat16); b=build(torch.float32)
print("tied ptr:", a.lm_head.weight.data_ptr()==a.model.embed_tokens.weight.data_ptr())
ba={n:t for n,t in a.named_buffers()}; bb={n:t for n,t in b.named_buffers()}
for n in ba:
    x,y=ba[n].float(),bb[n].float()
    d=(x-y).abs().max().item() if x.shape==y.shape else 'shape'
    if n.endswith(("inv_freq","embed_scale")) or 'rotary' in n: print(n, ba[n].dtype, "maxdiff vs fp32 build:", d, "val0:", x.flatten()[:1].tolist())
