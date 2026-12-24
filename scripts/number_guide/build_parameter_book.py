"""Write docs/number-guide/parameters.md from the checked inventory and the hand-written front part. No arguments. Fails on an unknown [[id]]."""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "docs/number-guide"; I = json.loads((R / "exp_output/number_guide/parameters/inventory.json").read_text()); I = I if isinstance(I, list) else I["entries"]
S = {"tested": "tested", "authors": "authors", "inferred": "inferred", "never_tried": "never tried"}; WHO = {"authors": "the model's authors", "comfyui": "ComfyUI", "us": "us", "test": "our tests"}
by = {e["id"]: e for e in I}; seen = {}
def head(e): return e["name"] if sum(x["name"] == e["name"] for x in I) == 1 else f"{e['name']} ({e['stage']})"
def slug(t): return re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-")
def link(i): return f"[{by[i]['name']}](#{slug(head(by[i]))})"
def path(p): return "`" + p.replace(str(R) + "/", "").replace("/home/newub/w/", "~/w/").replace("docs/research/sources/2026-12-20-conditioned-vocal/repos/", "") + "`"
def clean(v): return str(v).strip().rstrip(".")
def entry(e):
    o = [f"### {head(e)}", "", f"{clean(e['plain_meaning'])}. *{S[e['status']]}*", ""]; add = lambda k, v: o.append(f"- **{k}:** {clean(v)}.") if v not in (None, "", []) else None
    if e.get("dead"): add("Why it does nothing", e["dead"])
    add("Our value", e["our_value"]); add("Elsewhere", e.get("default_elsewhere")); add("Range", e.get("range")); o.append(f"- **Set in** {path(e['set_at'])}" + (f", **used in** {path(e['used_at'])}" if e.get("used_at") else "") + f"; chosen by {WHO.get(e['chosen_by'], e['chosen_by'])}.")
    add("Changes", e["affects"]); add("Works together with", ", ".join(link(x) if x in by else x for x in e.get("interacts_with") or [])); add("How to use it", e.get("how_to_use")); add("Too far when", e.get("too_far_sign"))
    for v in e.get("evidence") or []: o.append(f"- **Evidence:** {clean(v['number'])}: {clean(v['compared'])}" + (f" ({v['n']})" if v.get("n") not in (None, "", "0", 0) else "") + f". {path(v['doc'])}")
    if e.get("conflict"): add("Note", e["conflict"])
    return "\n".join(o) + "\n"
front = re.sub(r"\[\[(\w+)\]\]", lambda m: link(m[1]), (G / "parameters-front.md").read_text()); live = [e for e in I if not e.get("dead")]; dead = [e for e in I if e.get("dead")]; stages = list(dict.fromkeys(e["stage"] for e in I)); out = [front.rstrip() + "\n", "## All settings at a glance\n", f"{len(I)} settings: " + ", ".join(f"{sum(e['status'] == k for e in I)} {v}" for k, v in S.items()) + f". {len(dead)} of them do nothing in our workflow.\n"]
title = lambda s: s[0].upper() + s[1:]
for s in stages:
    L = [e for e in live if e["stage"] == s]
    if L: out.append(f"**{title(s)}**\n\n| Setting | Ours | Status |\n|---|---|---|\n" + "\n".join("| " + link(e["id"]) + " | " + (lambda v: v if len(v) < 110 else v[:107].rsplit(" ", 1)[0] + " …")(clean(e["our_value"]).replace("|", "/").replace("\n", " ")) + f" | {S[e['status']]} |" for e in L) + "\n")
for s in stages:
    L = [e for e in live if e["stage"] == s]
    if L: out += [f"## {title(s)}\n"] + [entry(e) for e in L]
out += ["## Settings that do nothing here\n"] + [entry(e) for e in dead]; t = "\n".join(out); (G / "parameters.md").write_text(t)
heads = {slug(l.lstrip("# ")) for l in t.splitlines() if l.startswith("#")}; bad = [a for a in re.findall(r"\]\(#([^)]+)\)", t) if a not in heads]; assert not bad, bad; print(len(I), "settings,", len(t.splitlines()), "lines, links fine")
