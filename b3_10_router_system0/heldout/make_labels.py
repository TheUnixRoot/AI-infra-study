#!/usr/bin/env python3
"""Blind labels for sample.jsonl, by position (see PROTOCOL.md). Anything not listed is OTRO."""
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BY_LABEL = {
    "CIENCIA": "10 20 24 26 29 31 33 47 50 52 54 62 63 68 75 88 97 102 103 113 116 117 122 123 125 145 150 152 153 154 157 161 "
               "173 174 175 177 187 189 193 201 206 208 209 219 222 223 224 253 257 258 269 278 285 289 291 294 308 316 319",
    "NUTRICION": "22 48 233 236 247",
    "DEPORTE": "",
    "LONGEVIDAD": "58 164 180",
    "LEGAL": "76 301",
    "FINANZAS": "5 14 70 165 248 252 300",
    "CODIFICACION": "3 36 40 41 42 67 71 81 82 92 94 98 104 109 110 115 121 124 131 135 139 141 155 156 160 176 178 185 186 188 "
                    "192 194 196 199 216 221 226 230 234 238 243 244 245 254 260 263 272 277 279 292 296 297 299 304 312",
    "ESCRITURA": "0 23 27 43 44 49 69 77 79 96 107 112 114 129 130 147 171 184 200 220 227 228 231 246 264 265 274 295 303 305 "
                 "306 310 318",
}
rows = [json.loads(line) for line in (HERE / "sample.jsonl").read_text(encoding="utf-8").splitlines()]
labels = {}
for label, positions in BY_LABEL.items():
    for p in map(int, positions.split()):
        assert p not in labels, f"position {p} labelled twice"
        labels[p] = label
with (HERE / "labels.jsonl").open("w", encoding="utf-8") as f:
    for i, r in enumerate(rows):
        f.write(json.dumps({"id": r["id"], "label": labels.get(i, "OTRO")}) + "\n")
print(collections.Counter(labels.get(i, "OTRO") for i in range(len(rows))).most_common())
