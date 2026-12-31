import base64, tiktoken
from pathlib import Path
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
def load(path):
    ranks = {base64.b64decode(t): int(r) for t, r in (l.split() for l in Path(path).read_bytes().splitlines() if l)}
    n = len(ranks)
    names = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>"}
    specials = {names.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 276)}
    return tiktoken.Encoding("qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)
