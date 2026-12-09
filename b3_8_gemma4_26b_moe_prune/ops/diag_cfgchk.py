import json,sys
sys.path.insert(0,r"D:\APPS\AI-infra-study\b3_8_gemma4_26b_moe_prune")
import moe_common as C
from pathlib import Path
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
ck=Path(r"D:\APPS\AI-infra-study\infra\scaleway-train\results\moegemma4\klqat\K24\pruned")
top,tc=C.read_config(ck)
cfg=Gemma4TextConfig.from_dict(dict(tc))
d=cfg.to_dict()
print("keys in ckpt text_config not in cfg:",[k for k in tc if k not in d])
for k in tc:
    if k in d and d[k]!=tc[k]: print("DIFF",k,tc[k],"->",d[k])
print({k:d.get(k) for k in ["rope_parameters","layer_types","sliding_window","final_logit_softcapping","hidden_size_per_layer_input","attention_k_eq_v","num_key_value_heads","num_global_key_value_heads","global_head_dim","head_dim","tie_word_embeddings","use_bidirectional_attention","vocab_size"]})
print("ckpt:",{k:tc.get(k) for k in ["global_head_dim","num_global_key_value_heads","head_dim","num_key_value_heads","num_attention_heads","attention_k_eq_v"]})
print("cfg attrs:",{k:getattr(cfg,k,'<none>') for k in ["global_head_dim","num_global_key_value_heads"]})
import inspect
from transformers.models.gemma4 import modeling_gemma4 as M
src=inspect.getsource(M.Gemma4TextAttention.__init__); print(src[:2200])
