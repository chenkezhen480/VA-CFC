"""Synthetic inner monologues, split by situation before adding context variants."""
import csv
import hashlib
import json
from pathlib import Path

from reference.dsh_semantic_va_cfc_pure import PurePythonSemanticVAHead

from .contrasts import contrasts

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
HEAD = DATA / "semantic_va_head_v4_4_ctx_qwen3_mrl128.json"
VECTORS = HERE / "mrl128.npz"
OUTPUT = HERE / "weights" / HEAD.name


def examples():
    lines = (DATA / "09_contextual_bilingual_va_corpus_v4_4.jsonl").read_text(encoding="utf8")
    for row in map(json.loads, lines.splitlines()):
        yield dict(row, source="legacy")

    with (HERE / "voices.tsv").open(encoding="utf8") as source:
        for i, row in enumerate(csv.DictReader(source, delimiter="\t")):
            for field, suffix in (("positive", "p"), ("negative", "n")):
                text = row[field]
                variants = [(row["prev"], text), ("", text)]
                if row["split"] == "train":
                    extra = ["等他再说两句。", "先听听他怎么说。", "我还想知道后面的事。",
                             "不过这件事还没完。", "等一会儿再接着聊。", "不知道他会怎么回。"]
                    start = ["我刚才只回了一个表情。", "我没说实话。", "事情有点复杂。",
                             "我嘴上说没关系。", "我刚才没好意思说。", "对方可能没看出来。"]
                    variants.extend([(row["prev"], text + extra[i % len(extra)]),
                                     ("怎么啦？", start[i % len(start)] + text),
                                     ("知道了。", start[(i + 2) % len(start)] + text + extra[(i + 3) % len(extra)])])
                for prev, curr in variants:
                    yield dict(source="voice", split=row["split"], prev=prev, curr=curr,
                               v=float(row["v" + suffix]), a=float(row["a" + suffix]))
    with (HERE / "plain.tsv").open(encoding="utf8") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            yield dict(source="plain", split=row["split"], prev=row["prev"], curr=row["curr"],
                       v=float(row["v"]), a=float(row["a"]))

    yield from contrasts()


def prompts(rows):
    head = PurePythonSemanticVAHead(HEAD)
    return [head.format_for_embedding(r["prev"], r["curr"]) for r in rows]


def digest(texts):
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
