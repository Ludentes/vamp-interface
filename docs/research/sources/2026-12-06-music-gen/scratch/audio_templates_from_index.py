"""List Audio-category templates (name, title, date, openSource) from a ComfyUI templates index.json."""
import json, sys
d = json.load(open(sys.argv[1]))
for cat in d:
    if cat.get("type") == "audio" or cat.get("title") == "Audio":
        print("CATEGORY:", cat.get("category"), "/", cat.get("title"), len(cat.get("templates", [])))
        for t in cat["templates"]:
            print(f"  {t['name']:45} | {t.get('title')} | {t.get('date')} | open={t.get('openSource')}")
