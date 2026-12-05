"""Builds report.html from compare.json and the run's step rewards."""
import html
import json
from pathlib import Path

HERE = Path(__file__).parent
d = json.loads((HERE / "compare.json").read_text())
steps = [0.6875, 0.375, 0.6875, 0.625, 0.75]
CONSOLE = "https://tinker.thinkingmachines.ai/training_runs/c2a52421-5098-595a-8b17-ee04bb19c723:train:0"
acc = d["accuracy"]
e = html.escape


def pct(x):
    return f"{x * 100:.1f}%"


rows = []
for p in d["puzzles"]:
    b = sum(x["score"] for x in p["base"])
    t = sum(x["score"] for x in p["trained"])
    rows.append(f"<tr><td>{e(', '.join(map(str, p['numbers'])))}</td><td class=n>{p['target']}</td>"
                f"<td><div class=bar><i style='width:{b * 25}%'></i></div><span>{b:.0f}/4</span></td>"
                f"<td><div class='bar t'><i style='width:{t * 25}%'></i></div><span>{t:.0f}/4</span></td></tr>")


def clean(a):
    a = a.split("<|message_model|>")[0] if "<answer>" not in a.split("<|message_model|>")[0] else a
    for tok in ("<|end_message|>", "<|message_model|>", "<|content_text|>"):
        a = a.replace(tok, "\n")
    return "…" + a.strip()[-220:]


ex = []
for p in d["puzzles"][:3]:
    s = p["trained"][0]
    ok = "correct" if s["score"] else e(s["why"])
    ex.append(f"<div class=ex><b>{e(', '.join(map(str, p['numbers'])))} → {p['target']}</b>"
              f"<span class={'ok' if s['score'] else 'no'}>{ok}</span><pre>{e(clean(s['answer']))}</pre></div>")

page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Countdown RL, free Tinker</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap" rel=stylesheet>
<style>
/* VOICE clinical lab report: what ran, what it proved, what it did not
   IDEA a run sheet: big result numbers on a colour field, the curve beside it
   PICTURE reward per step chart, then per-puzzle base vs trained bars
   COLOUR and TYPE black/white plus mint #b8f5d0; Space Grotesk + Inter
   LAYOUT half mint field with numbers, half chart; table and how-to below */
:root{{color-scheme:light dark;--bg:light-dark(#fff,#0b0b0b);--ink:light-dark(#0b0b0b,#f4f4f4);--mint:#b8f5d0;--mute:light-dark(#666,#9a9a9a);--line:light-dark(#e4e4e4,#262626)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(28px,4vw,64px) max(5vw,16px)}}
h1,h2{{font-family:"Space Grotesk",sans-serif;line-height:1.05;text-wrap:balance;margin:0 0 12px}}
h1{{font-size:clamp(30px,4.4vw,48px)}}h2{{font-size:24px;margin-top:8px}}
.top{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}}
.field{{background:var(--mint);color:#0b0b0b}}
.big{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px 28px;margin-top:24px}}
.big div b{{display:block;font:700 clamp(34px,5vw,54px)/1 "Space Grotesk",sans-serif}}
.big div span{{font-size:14px}}
.fig{{position:relative;min-height:340px}}.fig>svg{{position:absolute;inset:0;width:100%;height:100%}}
.lead{{max-width:62ch;color:var(--mute)}}.field .lead{{color:#1d3b2a}}
table{{border-collapse:collapse;width:100%;max-width:900px}}td,th{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;font-size:15px}}
th{{font-weight:600;color:var(--mute)}}.n{{text-align:right;font-variant-numeric:tabular-nums}}
td span{{font-variant-numeric:tabular-nums;font-size:14px;margin-left:8px;white-space:nowrap}}
.bar{{display:inline-block;width:110px;height:10px;background:var(--line);vertical-align:middle}}.bar i{{display:block;height:100%;background:var(--mute)}}.bar.t i{{background:#1fae63}}
.ex{{border-top:1px solid var(--line);padding:14px 0}}.ex b{{font-family:"Space Grotesk";margin-right:12px}}
.ok{{color:#1fae63;font-weight:600}}.no{{color:#d33;font-weight:600}}
pre{{overflow-x:auto;background:light-dark(#f5f5f5,#161616);padding:12px;font-size:13px;white-space:pre-wrap;margin:8px 0 0}}
code{{overflow-wrap:anywhere}}a{{color:inherit}}
.two{{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:40px}}
@media(max-width:800px){{.top,.two{{grid-template-columns:1fr}}}}
@media(max-width:600px){{table{{font-size:13px}}.bar{{width:60px}}}}
</style></head><body>
<div class=top>
 <section class="band field">
  <h1>RL on Tinker's free model runs end to end; 5 steps don't change accuracy</h1>
  <p class=lead>Countdown puzzles, <code>thinkingmachines/Inkling-2-Mini:peft:65536:free</code>, OpenTrain's Tinker RL loop from PR #39. 2026-12-05.</p>
  <div class=big>
   <div><b>5/5</b><span>steps finished, LoRA saved</span></div>
   <div><b>$0.00</b><span>free tier, rate-limited</span></div>
   <div><b>{pct(acc['base'])}</b><span>base, 16 new puzzles × 4</span></div>
   <div><b>{pct(acc['trained'])}</b><span>trained, same puzzles</span></div>
  </div>
 </section>
 <section class=band>
  <h2>Training reward per step</h2>
  <p class=lead>Mean reward of 16 attempts (4 puzzles × 4) each step. Noisy at this size; it's a liveness check.</p>
  <div class=fig><svg id=s></svg></div>
 </section>
</div>
<section class=band>
 <div class=two>
  <div>
   <h2>Base vs trained, puzzle by puzzle</h2>
   <p class=lead>16 puzzles from seed 1, none seen in training. Correct answers out of 4.</p>
   <div class=scroll><table><thead><tr><th>Numbers</th><th class=n>Target</th><th>Base</th><th>Trained</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
  </div>
  <div>
   <h2>What the trained model writes</h2>
   {''.join(ex)}
   <h2 style="margin-top:28px">Links and how to rerun</h2>
   <p><a href="{CONSOLE}">The run in Tinker's console</a> (sign in with your Tinker account).</p>
   <p>Checkpoint for sampling:</p><pre>tinker://c2a52421-5098-595a-8b17-ee04bb19c723:train:0/sampler_weights/tinker-20261204184234-b44897</pre>
   <p>From the worktree, all free:</p>
   <pre>uv run --extra tinker python smoke/tinker-countdown/run.py
uv run --extra tinker python smoke/tinker-countdown/try.py &lt;tinker:// path&gt;</pre>
   <p class=lead>To see a real gain, the next run would need roughly 50–100 steps and harder puzzles (the base already solves 72%).</p>
  </div>
 </div>
</section>
<script>{{
const r={json.dumps(steps)};const s=document.getElementById('s');
const draw=()=>{{const W=s.clientWidth,H=s.clientHeight,L=44,R=16,T=16,B=36;
const x=i=>L+i*(W-L-R)/(r.length-1),y=v=>T+(1-v)*(H-T-B);
let g='';for(const v of [0,.25,.5,.75,1])g+=`<line x1=${{L}} x2=${{W-R}} y1=${{y(v)}} y2=${{y(v)}} stroke="currentColor" opacity=.12 /><text x=${{L-8}} y=${{y(v)+4}} text-anchor=end font-size=12 fill="currentColor" opacity=.6>${{v*100}}%</text>`;
g+=`<polyline fill=none stroke="#1fae63" stroke-width=3 points="${{r.map((v,i)=>x(i)+','+y(v)).join(' ')}}"/>`;
r.forEach((v,i)=>{{g+=`<circle cx=${{x(i)}} cy=${{y(v)}} r=5 fill="#1fae63"/><text x=${{x(i)}} y=${{H-12}} text-anchor=middle font-size=12 fill="currentColor" opacity=.7>step ${{i+1}}</text><text x=${{x(i)}} y=${{y(v)-12}} text-anchor=middle font-size=13 fill="currentColor">${{Math.round(v*100)}}%</text>`}});
s.style.color=getComputedStyle(document.body).color;s.innerHTML=g}};
const ro=new ResizeObserver(draw);ro.observe(s);
}}</script></body></html>"""
(HERE / "report.html").write_text(page)
print("wrote report.html")
