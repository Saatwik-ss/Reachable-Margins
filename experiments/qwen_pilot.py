"""Finite factual paraphrase experiment. Run with Python 3.11, PyTorch and Transformers.

Usage: python qwen_pilot.py --output pilot.json [--checkpoint /path/to/snapshot]
Default uses the published Qwen checkpoint at the exact revision below.
"""
import argparse
import itertools
import json
import platform
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
# Subject, relation, correct answer, incorrect answer. One stable contrast per item.
FACTS = [
    ("Japan", "capital", "Tokyo", "Osaka"),
    ("France", "capital", "Paris", "Lyon"),
    ("Australia", "capital", "Canberra", "Sydney"),
    ("Brazil", "capital", "Brasilia", "Rio de Janeiro"),
    ("Canada", "capital", "Ottawa", "Toronto"),
    ("Italy", "capital", "Rome", "Milan"),
    ("gold", "symbol", "Au", "Ag"),
    ("sodium", "symbol", "Na", "K"),
    ("silver", "symbol", "Ag", "Au"),
    ("iron", "symbol", "Fe", "Ir"),
    ("lead", "symbol", "Pb", "Sn"),
    ("potassium", "symbol", "K", "P"),
]
ATOMIC_NUMBERS = [
    (name, "atomic", str(n), str(n + 1))
    for n, name in enumerate(("yttrium", "zirconium", "niobium", "molybdenum",
                              "technetium", "ruthenium", "rhodium", "palladium",
                              "silver", "cadmium", "indium", "tin"), start=39)
]
STEMS = {
    "capital": ["What is the capital of {}?", "Which city is the capital of {}?",
                "Name the capital city of {}.", "The capital city of {} is which of the following?"],
    "symbol": ["What is the chemical symbol for {}?", "Which symbol denotes the element {}?",
               "Name the chemical symbol of {}.", "The element {} has which of the following symbols?"],
    "atomic": ["What is the atomic number of {}?", "Which atomic number belongs to {}?",
               "Give the atomic number of {}.", "The element {} has which atomic number?"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=MODEL)
    parser.add_argument("--output", default="pilot.json", type=Path)
    parser.add_argument("--panel", choices=("initial", "atomic"), default="initial")
    args = parser.parse_args()
    torch.manual_seed(1701)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, revision=REVISION,
        dtype=dtype, device_map={"": device}, attn_implementation="eager")
    model.requires_grad_(False).eval()
    blocks = model.model.layers
    layers = [len(blocks) // 2 - 1, len(blocks) - 1]
    label_ids = [tokenizer.encode(s, add_special_tokens=False) for s in (" A", " B")]
    assert all(len(ids) == 1 for ids in label_ids)
    result = {"model": MODEL, "revision": REVISION, "torch": torch.__version__,
              "transformers": transformers.__version__, "python": platform.python_version(),
              "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
              "dtype": str(dtype), "blocks_one_based": [k+1 for k in layers],
              "labels": label_ids, "items": []}
    facts = FACTS if args.panel == "initial" else ATOMIC_NUMBERS
    result["panel"] = args.panel
    for idx, (subject, relation, correct, wrong) in enumerate(facts):
        answers = (correct, wrong) if idx % 2 == 0 else (wrong, correct)
        prompts = [stem.format(subject) + f"\nA. {answers[0]}\nB. {answers[1]}\nAnswer:"
                   for stem in STEMS[relation]]
        tokens = [tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                  for p in prompts]
        good, bad = (label_ids[idx % 2][0], label_ids[1 - idx % 2][0])

        def margins(logits):
            value = logits[:, -1, good].float() - logits[:, -1, bad].float()
            if not torch.isfinite(value).all():
                raise FloatingPointError("Nonfinite answer margin")
            return value

        states = {k: [] for k in layers}
        gradients = []
        natural = []
        # A detached midpoint output is the differentiation cut. The rest of the
        # sequence is retained in the forward pass, and only the last gradient is used.
        for ids in tokens:
            cut = []
            def capture_mid(_module, _inputs, output):
                output = output.detach().requires_grad_(True)
                cut.append(output)
                return output
            def capture_end(_module, _inputs, output):
                states[layers[-1]].append(output[0,-1].detach().clone())
            hooks = [blocks[layers[0]].register_forward_hook(capture_mid),
                     blocks[layers[1]].register_forward_hook(capture_end)]
            try:
                value = margins(model(ids, use_cache=False).logits)
                natural.append(float(value.detach().item()))
                gradients.append(torch.autograd.grad(value.sum(), cut[0])[0][0,-1].detach().float())
                if not torch.isfinite(gradients[-1]).all():
                    raise FloatingPointError("Nonfinite site gradient")
                states[layers[0]].append(cut[0][0,-1].detach().clone())
            finally:
                for hook in hooks:
                    hook.remove()
        rows = []
        for k, u in itertools.product(layers, range(len(tokens))):
            for v in range(len(tokens)):
                def transplant(_module, _inputs, output):
                    output = output.clone()
                    output[0, -1] = states[k][v]
                    return output
                hook = blocks[k].register_forward_hook(transplant)
                try:
                    with torch.no_grad():
                        value = margins(model(tokens[u], use_cache=False).logits).item()
                finally:
                    hook.remove()
                if u == v and abs(value - natural[u]) > 1e-5:
                    raise ArithmeticError("Self-transplant changed the intact margin")
                row = dict(block=k+1, recipient=u, donor=v, cross=value)
                if k == layers[0]:
                    delta = states[k][v].float() - states[k][u].float()
                    row["linear"] = float(gradients[u] @ delta)
                    row["norm"] = float(delta.norm())
                    row["gradient_norm"] = float(gradients[u].norm())
                rows.append(row)
        result["items"].append(dict(subject=subject, relation=relation, prompts=prompts,
                                    correct=correct, correct_label="AB"[idx % 2],
                                    token_lengths=[t.shape[1] for t in tokens],
                                    natural=natural, patches=rows))
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Finished {idx + 1}/{len(facts)}", flush=True)


if __name__ == "__main__":
    main()
