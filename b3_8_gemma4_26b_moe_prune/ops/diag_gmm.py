import sys,torch
sys.path.insert(0,r"D:\APPS\AI-infra-study\b3_8_gemma4_26b_moe_prune")
import dummy_moe as D, moe_common as C
from pathlib import Path
out=Path(r"D:\APPS\AI-infra-study\b3_1_hadamard_bonsai\.tmp\dummy_gmm"); 
D.build(out, vocab=2048) if False else D.build(out)
m=C.load_text_causal_lm(out, dtype=torch.float32, device="cpu")
print("impl:", m.config._experts_implementation)
ids=torch.randint(5,2000,(1,64))
with torch.no_grad():
    outs={}
    for impl in ["eager","grouped_mm","batched_mm"]:
        try:
            m.config._experts_implementation=impl
            for l in m.model.layers:
                if hasattr(l,'experts'): l.experts.config._experts_implementation=impl
            outs[impl]=m.model(input_ids=ids).last_hidden_state
        except Exception as e: print(impl,"ERR",repr(e)[:150])
b=outs["eager"]
for k,v in outs.items(): print(k,(v-b).abs().max().item())
