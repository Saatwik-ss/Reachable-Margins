"""Reconstruct the discarded setup checks on the complete initial panel."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from locations import DATA


def probe(panel, checkpoint, mode):
    torch.manual_seed(1701)
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    kwargs = dict(revision=panel["revision"])
    tok = AutoTokenizer.from_pretrained(checkpoint,**kwargs)
    model = AutoModelForCausalLM.from_pretrained(checkpoint,**kwargs,dtype=dtype,
        attn_implementation="eager",device_map={"":"cuda"}).eval().requires_grad_(False)
    labels = [tok.encode(s,add_special_tokens=False) for s in (" A"," B")]
    assert labels == panel["labels"]
    rows = []
    with torch.no_grad():
        for item in panel["items"]:
            good = "AB".index(item["correct_label"])
            def margin(ids):
                logits = model(ids,use_cache=False).logits[:,-1].float()
                return logits[:,labels[good][0]]-logits[:,labels[1-good][0]]
            tokens = [tok(p,return_tensors="pt",add_special_tokens=False).input_ids.cuda()
                      for p in item["prompts"]]
            states = {b:[] for b in panel["blocks_one_based"]}
            def capture(block):
                def hook(_module,_args,out):
                    states[block].append(out[0,-1].clone())
                return hook
            hooks = [model.model.layers[b-1].register_forward_hook(capture(b)) for b in states]
            try:
                baseline = [margin(ids).item() for ids in tokens]
            finally:
                for hook in hooks:
                    hook.remove()
            for u,raw in enumerate(baseline):
                key = dict(subject=item["subject"],template=u+1)
                if mode=="fp16":
                    finite = bool(torch.isfinite(torch.tensor(raw)))
                    rows.append(dict(**key,finite=finite,margin=raw if finite else None))
                    continue
                for b,donors in states.items():
                    def transplant(_module,_args,out):
                        out = out.clone()
                        out[:,-1] = torch.stack(donors)
                        return out
                    handle = model.model.layers[b-1].register_forward_hook(transplant)
                    try:
                        batch = margin(tokens[u].expand(4,-1).contiguous()).tolist()
                    finally:
                        handle.remove()
                    rows.append(dict(**key,block=b,singleton=raw,batched_self=batch[u],
                                     error=abs(batch[u]-raw)))
    return rows


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--checkpoint")
    cli.add_argument("--mode",choices=("fp16","mixed"),required=True)
    args = cli.parse_args()
    panel = json.loads((DATA/"pilot.json").read_text(encoding="utf-8"))
    records = probe(panel,args.checkpoint or panel["model"],args.mode)
    result = dict(mode=args.mode,revision=panel["revision"],torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(),records=records)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
