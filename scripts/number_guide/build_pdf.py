"""The number guide as PDFs for a phone: narrow pages, large text, diagrams top to bottom, wide tables shrunk or turned into cards.
Usage: uv run --no-project --with beautifulsoup4 --with lxml python scripts/number_guide/build_pdf.py     writes docs/number-guide/pdf/{number-guide,number-guide-reference}.pdf
The PDFs are git-ignored: build them again after a change of the text. Needs pandoc, Google Chrome, the playground's node_modules (playwright) and any local copy of mermaid.min.js (MERMAID=path)."""
import os, re, subprocess, sys
from pathlib import Path
from bs4 import BeautifulSoup
R = Path(__file__).resolve().parents[2]; D = R / "docs/number-guide"; W = R / "exp_output/number_guide/pdf"; OUT = D / "pdf"
BOOKS = {"number-guide": ("The number guide", "One sung word through every network", ["README", "score", "singer", "mix", "latent", "codes", "words", "generator", "judges", "learning", "findings"]),
         "number-guide-reference": ("The number guide: reference", "Every setting, and the evidence for every claim", ["parameters", "claims"])}
MER = os.environ.get("MERMAID") or next((str(p) for p in Path.home().glob(".claude/plugins/marketplaces/*/plugins/*/assets/vendor/mermaid.min.js")), None)
CSS = """@page{size:90mm 160mm;margin:7mm 6mm 9mm;@bottom-center{content:counter(page);font:8pt sans-serif;color:#777}}
*{box-sizing:border-box}body{font:11.5pt/1.42 'Noto Sans','DejaVu Sans',sans-serif;color:#1a1a1a;margin:0;overflow-wrap:anywhere;hyphens:manual}
h1{font-size:19pt;line-height:1.2;margin:0 0 5mm;break-before:page;overflow-wrap:normal}h2{font-size:14.5pt;line-height:1.25;margin:7mm 0 2.5mm;break-after:avoid;overflow-wrap:normal}h3,h4{font-size:12.5pt;margin:5mm 0 2mm;break-after:avoid;overflow-wrap:normal}
p,li{orphans:2;widows:2}ul,ol{padding-left:5.5mm}a{color:#0b57a4;text-decoration:none}code{font:.86em 'DejaVu Sans Mono',monospace;background:#f1f1ee;padding:0 .15em}
pre{background:#f5f5f2;padding:2mm;font-size:8pt;line-height:1.35;white-space:pre;break-inside:avoid}pre code{background:none;font-size:1em}img{max-width:100%;max-height:135mm;display:block;margin:3mm auto;break-inside:avoid}
table{border-collapse:collapse;width:100%;margin:3mm 0;font-size:9.5pt;line-height:1.3}th,td{border:.2mm solid #bbb;padding:1mm 1.3mm;text-align:left;vertical-align:top;overflow-wrap:normal}th{background:#eeeee9}tr{break-inside:avoid}thead{display:table-header-group}
.card{border:.2mm solid #bbb;border-radius:1mm;padding:1.5mm 2mm;margin:2mm 0;font-size:10pt;line-height:1.35;break-inside:avoid}.card>div:first-child{font-weight:600}.card .k{color:#666;font-weight:400}
.mermaid{margin:3mm 0;text-align:center;break-inside:avoid}.mermaid svg{max-width:100%!important;max-height:118mm}math[display=block]{font-size:13pt;margin:0}p:has(>math[display=block]){margin:3mm 0;padding:2mm 0;break-inside:avoid}
.cover{height:140mm;display:flex;flex-direction:column;justify-content:center}.cover h1{break-before:auto;font-size:25pt}.toc{break-before:page}.toc h2{margin-top:0}.toc a{display:block;padding:1.1mm 0;font-size:10.5pt;border-bottom:.2mm solid #ddd}blockquote{border-left:1mm solid #ccc;margin:3mm 0;padding-left:3mm;color:#444}"""
JS = """window.build=async()=>{const w=document.body.clientWidth;mermaid.initialize({startOnLoad:false,theme:'neutral',flowchart:{useMaxWidth:true,nodeSpacing:22,rankSpacing:26,padding:8},themeVariables:{fontSize:'15px'}});
await document.fonts.ready;await mermaid.run({querySelector:'.mermaid'});const bad=[],long=[];
for(const t of document.querySelectorAll('table')){let s=9.5;while(t.scrollWidth>w+1&&s>7.6){s-=.3;t.style.fontSize=s+'pt'}
 const cells=[...t.querySelectorAll('tbody td')],n=t.querySelectorAll('thead th').length,wordy=cells.some(c=>c.textContent.length>(n>3?40:150));
 if(t.scrollWidth>w+1||n>3&&wordy||n==3&&wordy&&cells.some(c=>c.offsetHeight>170)){const h=[...t.querySelectorAll('thead th')].map(x=>x.innerHTML),b=document.createElement('div');
  for(const r of t.querySelectorAll('tbody tr')){const c=document.createElement('div');c.className='card';[...r.children].forEach((d,i)=>{if(!d.textContent.trim())return;const e=document.createElement('div');e.innerHTML=(h[i]&&h[i].trim()?'<span class=k>'+h[i]+':</span> ':'')+d.innerHTML;c.append(e)});b.append(c)}t.replaceWith(b)}}
for(const m of document.querySelectorAll('math[display=block]')){let s=13;while(m.scrollWidth>w+1&&s>8){s-=.3;m.style.fontSize=s+'pt'}if(m.scrollWidth>w+1)bad.push('formula: '+m.textContent.slice(0,60))}
for(const c of document.querySelectorAll('pre')){let s=8;while(c.scrollWidth>c.clientWidth+1&&s>5.2){s-=.2;c.style.fontSize=s+'pt'}if(c.scrollWidth>c.clientWidth+1)c.style.fontSize='8pt',c.innerHTML=c.textContent.replace(/\\n$/,'').split('\\n').map(l=>'<div style="white-space:pre-wrap;padding-left:5mm;text-indent:-5mm">'+l.replace(/&/g,'&amp;').replace(/</g,'&lt;')+'</div>').join(''),long.push(c.textContent.slice(0,50))}
for(const e of document.querySelectorAll('body *'))if(e.getBoundingClientRect().right>w+2&&!e.closest('svg')&&!e.closest('math'))bad.push(e.tagName+': '+e.textContent.slice(0,60));
for(const m of document.querySelectorAll('math'))if(m.getBoundingClientRect().right>w+2)bad.push('math: '+m.textContent.slice(0,60));
return {bad,long,cards:document.querySelectorAll('.card').length,diagrams:document.querySelectorAll('.mermaid svg').length,broken:[...document.images].filter(i=>!i.naturalWidth).map(i=>i.src),deadlinks:[...document.querySelectorAll('a[href^="#"]')].filter(a=>!document.getElementById(decodeURIComponent(a.hash.slice(1)))).map(a=>a.getAttribute('href'))}}"""


def chapter(name: str, inside: list[str]) -> tuple[str, str]:
    md = re.sub(r"\A---\n.*?\n---\n", "", (D / f"{name}.md").read_text(encoding="utf-8"), flags=re.S)
    md = re.sub(r"(```mermaid\n\s*(?:flowchart|graph)) (?:LR|RL)", r"\1 TD", md)
    md = re.sub(r"^\$\$(.+)\$\$$", lambda m: "\n\n".join(f"$${x.strip()}$$" for x in re.split(r"\\qquad|\\quad", m[1])), md, flags=re.M)   # one formula per line
    s = BeautifulSoup(subprocess.run(["pandoc", "-f", "gfm+tex_math_dollars", "-t", "html5", "--mathml", "--wrap=none"], input=md, text=True, capture_output=True, check=True).stdout, "lxml")
    for e in s.find_all(id=True):
        e["id"] = f"{name}--{e['id']}"
    for p in s.select("pre.mermaid"):
        d = s.new_tag("div", attrs={"class": "mermaid"}); d.string = p.get_text(); p.replace_with(d)
    for i in s.find_all("img"):
        i["src"] = (D / i["src"]).resolve().as_uri()
    for a in s.find_all("a", href=True):
        h = a["href"]; f, _, frag = h.partition("#"); stem = Path(f).stem if f else name
        if re.match(r"https?:", h):
            continue
        if (not f or (f.endswith(".md") and "/" not in f)) and stem in inside:
            a["href"] = f"#{stem}--{frag}" if frag else f"#{stem}"
        else:
            a.unwrap()                                   # a file of the repository: no use on a phone
    title = s.find("h1").get_text()
    s.find("h1")["id"] = name
    return title, s.body.decode_contents()


def main() -> None:
    W.mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)
    if not MER:
        sys.exit("mermaid.min.js not found: set MERMAID=path")
    for book, (title, sub, names) in BOOKS.items():
        ch = [(n, *chapter(n, names)) for n in names]
        toc = "".join(f'<a href="#{n}">{t}</a>' for n, t, _ in ch)
        (W / f"{book}.html").write_text(f"<!doctype html><html lang=en><meta charset=utf-8><title>{title}</title><style>{CSS}</style><body><div class=cover><h1>{title}</h1><p>{sub}</p></div>"
            f"<div class=toc><h2>Contents</h2>{toc}</div>{''.join(b for *_, b in ch)}<script src='{Path(MER).as_uri()}'></script><script>{JS}</script>", encoding="utf-8")
    js = """const {chromium}=require('@playwright/test');(async()=>{const b=await chromium.launch({channel:'chrome'});let rc=0;
for(const [h,p] of JSON.parse(process.argv[1])){const g=await b.newPage({viewport:{width:Math.round(78/25.4*96),height:544}});await g.emulateMedia({media:'print'});await g.goto(h);const r=await g.evaluate(()=>window.build());
console.log(p.split('/').pop(),JSON.stringify(r));if(r.bad.length||r.broken.length||r.deadlinks.length)rc=1;await g.pdf({path:p,preferCSSPageSize:true,printBackground:true,outline:true,tagged:true})}await b.close();process.exit(rc)})()"""
    import json
    sys.exit(subprocess.run(["node", "-e", js, json.dumps([[(W / f"{b}.html").as_uri(), str(OUT / f"{b}.pdf")] for b in BOOKS])], cwd=R / "playground").returncode)


if __name__ == "__main__":
    main()
