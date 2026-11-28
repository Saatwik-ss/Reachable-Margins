from pathlib import Path
import itertools
import json
from locations import DATA
rows=json.loads((DATA / "swapped.json").read_text(encoding="utf-8"))
def signs(values):
    return ''.join('+' if x>0 else '-' if x<0 else '0' for x in values)
orig_mixed=swap_mixed=both=edges=retained=same=0
for subject, group in itertools.groupby(rows,key=lambda r:r['subject']):
    item=list(group)
    orig,swap=([r[k] for r in item] for k in ('original','swapped'))
    om=min(orig)<0<max(orig)
    sm=min(swap)<0<max(swap)
    orig_mixed+=om; swap_mixed+=sm; both+=om and sm
    for i,j in itertools.combinations(range(4),2):
        if orig[i]*orig[j]<0:
            edges+=1
            if swap[i]*swap[j]<0:
                retained+=1
                same+=orig[i]*swap[i]>0
    print(subject,signs(orig),signs(swap),swap)
print("Mixed items original / swapped / both:",orig_mixed,swap_mixed,both)
print("Opposite-sign pairs original / retained / retained direction:",edges,retained,same)
