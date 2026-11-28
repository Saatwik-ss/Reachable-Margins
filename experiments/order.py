"""Run from this folder. Requires the checkpoint, torch, transformers and accelerate."""
from pathlib import Path
import argparse
import json
import torch
import transformers

from locations import DATA

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, default=DATA / 'atomic.json')
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--checkpoint', default=None)
args = parser.parse_args()
data = json.loads(args.input.read_text(encoding='utf-8'))
args.checkpoint = args.checkpoint or data['model']
assert torch.cuda.is_bf16_supported()
torch.manual_seed(1701)
tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint,revision=data['revision'])
model = transformers.AutoModelForCausalLM.from_pretrained(args.checkpoint,revision=data['revision'],
    dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='eager').eval()
labels = [tokenizer.encode(x,add_special_tokens=False) for x in (' A',' B')]
assert labels == data['labels']
def score(text, good):
    ids = tokenizer(text,return_tensors='pt',add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        logits = model(ids,use_cache=False).logits[0,-1].float()
        return (logits[labels[good][0]]-logits[labels[1-good][0]]).item()
rows = []
for item in data['items']:
    good = 'AB'.index(item['correct_label'])
    for idx,(prompt,archived) in enumerate(zip(item['prompts'],item['natural'])):
        stem,a,b,tail = prompt.split('\n')
        swapped = '\n'.join([stem,'A. '+b[3:],'B. '+a[3:],tail])
        original = score(prompt,good)
        assert original == archived,(item['subject'],idx,original,archived)
        rows.append(dict(subject=item['subject'],template=idx+1,prompt=swapped,
                         original=original,swapped=score(swapped,1-good)))
    print(item['subject'],flush=True)
args.output.write_text(json.dumps(rows,indent=2,allow_nan=False), encoding='utf-8')
