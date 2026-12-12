import subprocess, sys, re
sys.path.insert(0, "/Users/manit_bohra/Desktop/projects/opentrain/research_notes/task-creation/calibration")
import patch_features as pf
R = sys.argv[1]
def git(*a): return subprocess.run(["git","-C",R,*a],capture_output=True,text=True).stdout
def u0(base, ref):
    diff = git("diff","-U0","--no-renames","--no-color",base,ref)
    files=set(); hunks=0; spread=0; names=set(); cur=None; last=None
    for line in diff.splitlines():
        if line.startswith("diff --git "): cur,last=None,None; continue
        if line.startswith("+++ "):
            p=line[4:].removeprefix("b/")
            if p=="/dev/null" or pf.DOCS.search(p): cur=None
            else: cur=p; files.add(p)
            continue
        if line.startswith("--- ") and cur is None:
            o=line[4:].removeprefix("a/")
            if o!="/dev/null" and not pf.DOCS.search(o): files.add(o)
            continue
        m=re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@ ?(.*)$",line)
        if m and cur is not None:
            hunks+=1; s,c=int(m.group(1)),int(m.group(2) or "1")
            if last is not None: spread=max(spread,s-last)
            last=s+c; n=pf._context_name(m.group(3))
            if n: names.add(n)
    return dict(files=len(files),hunks=hunks,spread=spread,functions=max(len(names),1 if hunks else 0))
shas = git("rev-list","--no-merges","-n","300","HEAD").split()
agree={k:0 for k in ["files","hunks","spread","functions"]}; n=0; bad=[]
for s in shas:
    a=u0(s+"^",s); p=pf.features(git("diff","--no-renames","--no-color",s+"^",s))
    if a["hunks"]==0: continue
    n+=1
    for k in agree:
        agree[k]+= a[k]==p[k]
        if a[k]!=p[k] and len(bad)<6: bad.append((s[:8],k,a[k],p[k]))
print(n, {k:round(v/n,3) for k,v in agree.items()}); print(bad)
