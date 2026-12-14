import sys, base64, os, html
xml_path, out_html, title = sys.argv[1], sys.argv[2], sys.argv[3]
b64 = base64.b64encode(open(xml_path,'rb').read()).decode()
dist = os.path.abspath("node_modules/@coderline/alphatab/dist")
open(out_html,"w").write(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>body{{margin:0;background:#fff;font-family:sans-serif}} h3{{margin:8px 16px}}</style>
<script src="file://{dist}/alphaTab.js"></script></head><body>
<h3>{html.escape(title)}</h3><div id="at"></div>
<script>
const bytes = Uint8Array.from(atob("{b64}"), c => c.charCodeAt(0));
const api = new alphaTab.AlphaTabApi(document.getElementById('at'), {{
  core: {{ useWorkers: false, fontDirectory: "file://{dist}/font/", enableLazyLoading: false }},
  display: {{ layoutMode: alphaTab.LayoutMode.Page, scale: 0.9 }},
  player: {{ enablePlayer: false }}
}});
api.error.on(e => {{ document.body.insertAdjacentHTML('beforeend', '<pre>ERR '+e+'</pre>'); }});
api.load(bytes);
</script></body></html>""")
