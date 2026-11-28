"""Typeset the experimental results from the generated JSON and CSV tables."""
import csv
import json
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from locations import RESULTS

INK, TEAL, RULE = "#17262c", "#00655e", "#c2ccca"
LEFT, RIGHT = 55, 557


def run():
    s = json.loads((RESULTS/"summary.json").read_text())
    with (RESULTS/"intervals.csv").open(newline="",encoding="utf-8") as stream:
        intervals = list(csv.DictReader(stream))
    c = Canvas(str(RESULTS/"results.pdf"),pagesize=letter,invariant=1)
    c.setTitle("What can an activation patch tell us about a prompt? | Experimental results")
    c.setAuthor("Reachable margins research artifact")
    def label(x,y,text,size=10,font="Helvetica",color=INK):
        c.setFillColor(color)
        c.setFont(font,size)
        c.drawString(x,y,str(text))
    def para(y,text):
        style = ParagraphStyle("body",fontName="Times-Roman",fontSize=12,leading=16,textColor=colors.HexColor(INK))
        p = Paragraph(escape(text),style)
        _, height = p.wrap(RIGHT-LEFT,1000)
        p.drawOn(c,LEFT,y-height)
        return y-height
    def header(page,title):
        label(LEFT,749,"REACHABLE MARGINS   /   EXPERIMENTAL RESULTS",9,"Helvetica-Bold",TEAL)
        label(LEFT,704,title,24,"Times-Bold")
        c.setStrokeColor(RULE)
        c.line(LEFT,51,RIGHT,51)
        label(LEFT,35,"Qwen2.5-1.5B  |  Base checkpoint  |  Finite factual paraphrase panels",8)
        label(RIGHT-20,35,f"{page} / 3",8)
    def heading(y,text):
        label(LEFT,y,text,14,"Helvetica-Bold")
    def table(y,heads,rows,xs,step=22):
        for x,h in zip(xs,heads):
            label(x,y,h,9,"Helvetica-Bold")
        c.setStrokeColor(RULE)
        c.line(LEFT,y-6,RIGHT,y-6)
        for row in rows:
            y-=step
            for x,val in zip(xs,row):
                label(x,y,val,10)
        c.line(LEFT,y-8,RIGHT,y-8)
        return y-16

    header(1,"A paraphrase can reverse the preferred answer")
    para(680,"We scored the correct answer letter against its foil for four phrasings of each question. A positive margin favors the correct option. Every prompt in the initial panel favored it. The harder atomic-number panel contained six questions with both positive and negative margins.")
    panels = [s["panels"][k] for k in ("initial","atomic")]
    table(598,["Panel","Questions","Positive","Tied","Negative","Mixed"],[
        [name,*[p[k] for k in ("questions","positive","ties","negative","mixed")]]
        for name,p in zip(("Capitals and symbols","Atomic numbers"),panels)],[55,211,289,366,414,507])
    heading(502,"Silver: a site transplant and a full prompt edit")
    para(484,"Both prompts offered 47 and 48 in the same order. We copied the final-token vector after block 14 of the second phrasing into the first. The recipient still preferred 47 after the transplant. The intact donor preferred 48.")
    silver = s["silver"]
    zero,scale = 344,80
    c.setStrokeColor(RULE)
    c.line(zero,325,zero,413)
    for y,name,k in [(394,"Original recipient","recipient"),(369,"Patched recipient","crossed"),(344,"Intact donor","donor")]:
        val=silver[k]
        label(LEFT,y,name,10)
        c.setFillColor(TEAL if val>0 else "#a44728")
        c.rect(min(zero,zero+scale*val),y-1,abs(scale*val),10,stroke=0,fill=1)
        label(480,y,f"{val:+.3f}",10,"Helvetica-Bold")
    label(zero-2,313,"0",8)
    label(LEFT,292,"Correct-minus-foil margin in logits. Bars share a zero baseline.",9)
    heading(250,"How much of the edit did the site capture?")
    table(222,["Block 14, median","Full edit","Site patch","Omitted effect","Cycle floor*"],[
        [name,*[f"{p['blocks']['14']['median_abs'][k]:.3f}" for k in ("intact_change","site","omitted")],
         f"{p['blocks']['14']['median_floor']:.3f}"] for name,p in zip(("Initial","Atomic"),panels)],
        [55,187,271,358,470])
    para(145,"The first three medians use absolute effects over 144 directed edits per panel. *The cycle floor is a lower bound on the maximum omitted effect for each question, then summarized across questions. For silver alone the site effect was +0.125 and the omitted effect was -1.875 logits.")
    c.showPage()

    header(2,"What the transferred bound recovered")
    t=s["transfer"]
    para(680,f"The largest absolute omitted effect in the initial panel was {t['budget']:.2f} logits. We applied that tolerance to every atomic edge. For each question we chose two anchors by the round-trip minimax rule, then checked the two remaining intact margins against their intervals.")
    strata=t["strata"]
    table(600,["Atomic questions","Questions","Covered / withheld","Signs resolved"],[
        [name,r["questions"],f"{r['covered']} / {r['margins']}",r["signed"]] for name,r in
        ((label_,strata[key]) for label_,key in (("Budget holds","valid"),("Budget exceeded","invalid"),("All questions","all")))],
        [55,221,326,462])
    para(501,"On the 11 budget-valid questions, inclusion follows from the verified edge bounds. The combined 23/24 count describes this finite panel. All intervals included zero. Transferring a tolerance across the two question sets supplied no nominal probabilistic coverage guarantee.")
    heading(418,"The single missed margin")
    miss=[r for r in intervals if r["subject"]=="molybdenum" and r["method"]=="round_trip"]
    table(391,["Question","Anchors","Withheld","Interval","Observed","Covered"],[
        ["Molybdenum",f"{r['a']}, {r['b']}",r["template"],f"[{float(r['low']):.3f}, {float(r['high']):.3f}]",
         f"{float(r['margin']):+.3f}","Yes" if r["covered"]=="True" else "No"] for r in miss],
        [55,163,226,295,420,503])
    para(320,"The maximum omitted effect on this question was 4.00. Two of the six possible anchor pairs, (1, 4) and (2, 4), had incompatible readings. Those pairs admit no feasible anchored interval.")
    heading(249,"Anchor placement on the 11 budget-valid questions")
    table(221,["Two-anchor design","Mean worst midpoint error","Mean interval width"],[
        [label_,f"{v['max_error']:.3f}",f"{v['mean_width']:.3f}"] for label_,v in
        ((n,t["comparison"][k]) for n,k in (("Round-trip","round_trip"),("Euclidean","euclidean"),("Uniform","uniform")))],
        [55,242,432])
    para(123,"The error is the maximum over two withheld phrasings, averaged across questions. Uniform placement averages all six pairs within each question. The theorem optimizes worst-case error over compatible readouts. This table compares realized errors on a retrospectively selected subset.")
    c.showPage()

    header(3,"Option order, prediction and numerical checks")
    o=s["order"]
    para(680,f"All {o['replayed']} original atomic margins replayed exactly before the two option strings were exchanged. Of {o['mixed']} originally mixed questions, {o['both']} remained mixed. Of {o['opposite']} originally opposite-sign phrasing pairs, {o['retained']} remained opposite and {o['same_direction']} retained their original direction. Silver favored 47 in all four swapped phrasings.")
    heading(589,"Can the first phrasing predict errors on the others?")
    r=s["ranking"]
    gain=r["gains_over_anchor"]
    labels=("Nearest-neighbor isolation","Anchor margin","Anchor plus derivative","Exact patched margin")
    table(562,["Ranking score","Average precision","95% interval for gain over anchor"],[
        [name,f"{r['ap'][i]:.3f}",f"[{gain[0][i]:.3f}, {gain[1][i]:.3f}]" if i>=2 else ""] for i,name in enumerate(labels)],
        [55,259,379],step=19)
    para(459,f"The foil was preferred on {r['negative']} of {r['nontied']} nontied, unanchored atomic prompts. Intervals resample the 12 whole questions in pairs across scores ({r['draws']:,} draws, seed {r['bootstrap_seed']}). Neither reported interval excludes zero.")
    heading(387,"Numerical controls and finite prompt inversion")
    lp=s["theory_check"]
    dist=silver["midpoint_distances"]
    para(366,f"All 192 identity transplants returned their recipient margin. All 384 block-28 crosses returned the donor margin, including the identity cases. For silver, the midpoint of templates 3 and 4 lay {dist[0]:.3f} and {dist[1]:.3f} residual units from templates 1 and 2. Template 2 was the nearest of the two permitted prompts.")
    para(281,f"Independent linear programs checked two extrema with fixed anchors and one common-anchor diameter at each of {lp['vertices']} vertices in {lp['graphs']} seeded graphs. All {lp['lp_solves']} comparisons agreed within absolute tolerance 1e-8. The graph checks supplement the proofs in the illustrated manuscript.")
    heading(207,"Scope of the evidence")
    checks=s["reconstructed_diagnostics"]
    para(187,f"The reconstructed FP16 diagnostic produced {checks['fp16']['nonfinite']} nonfinite scores among {checks['fp16']['prompts']} initial prompts. Using four donors per batch against a singleton reference produced a maximum block-14 identity error of {checks['14']['max_self_error']:.3f} logits. The retained experiments used singleton BF16. These forced choices on one checkpoint cannot establish free-generation error rates, a causal role for isolation, or coverage under distribution shift.")
    c.showPage()
    c.save()


if __name__=="__main__":
    run()
