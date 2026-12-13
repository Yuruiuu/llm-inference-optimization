"""Prepare fixed, disjoint calibration and evaluation document QA pools."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/qa"
MODEL = ROOT / "models/Qwen2.5-7B-Instruct"
SEED = 4729
SOURCES = {
    "squad-dev.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
    "multifieldqa_en.jsonl": "https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip#data/multifieldqa_en.jsonl",
}
SYSTEM = "Answer in English using only the given document. Give the answer and a brief supporting reason in at most two sentences."


def messages(context, question):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Document:\n{context}\n\nQuestion: {question}"},
    ]


def build():
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    short = []
    for article in json.loads((DATA / "squad-dev.json").read_text())["data"]:
        for entry in article["paragraphs"]:
            qa = rng.choice(entry["qas"])
            short.append((qa["id"], entry["context"], qa["question"], [a["text"] for a in qa["answers"]]))
    long = []
    with (DATA / "multifieldqa_en.jsonl").open() as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            long.append((str(row.get("_id", index)), row["context"], row["input"], row["answers"]))

    items = []
    for kind, source, rows, minimum, maximum in [
        ("short", "SQuAD-v1.1-dev", short, 100, 480),
        ("long", "LongBench-MultiFieldQA-en", long, 2600, 7200),
    ]:
        rng.shuffle(rows)
        selected = 0
        seen = set()
        for key, context, question, answers in rows:
            if context in seen:
                continue
            chat = messages(context, question)
            tokens = len(tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True))
            if not minimum <= tokens <= maximum:
                continue
            seen.add(context)
            items.append({
                "id": f"{kind}-{key}", "kind": kind, "source": source,
                "split": "calibration" if selected < 12 else "evaluation",
                "messages": chat, "reference_answers": answers, "prompt_tokens": tokens,
                "max_tokens": 64,
            })
            selected += 1
            if selected == 72:
                break
        if selected < (60 if kind == "short" else 36):
            raise RuntimeError(f"Insufficient {kind} requests: {selected}")

    with (DATA / "requests.jsonl").open("w") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest = {
        "seed": SEED, "tokenizer": str(MODEL.relative_to(ROOT)),
        "sources": {
            name: {"url": url, "sha256": hashlib.sha256((DATA / name).read_bytes()).hexdigest()}
            for name, url in SOURCES.items()
        },
        "counts": {"/".join(key): n for key, n in Counter((x["split"], x["kind"]) for x in items).items()},
        "construction": "One question per unique source passage. Full contexts only. Eligibility by Qwen chat template token count.",
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    build()
