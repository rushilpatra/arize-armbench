"""Render the saved notebook as offline HTML. No cell execution."""
from html import escape
import base64
import json
from pathlib import Path

import mistune

markdown = mistune.create_markdown(plugins=["table"])
notebook = json.loads(Path("cookbook.ipynb").read_text())
page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>When should a video agent take a second look?</title>
<style>
*{box-sizing:border-box}body{background:#faf9f5;color:#182c2b;margin:0;font:17px/1.62 system-ui}
main{max-width:840px;margin:auto;padding:36px 5vw 90px} @media(min-width:950px){main{padding-inline:24px}}
nav{font-size:12px;font-weight:650;letter-spacing:1.3px;color:#09685c;border-top:4px solid;padding-top:14px}
h1,h2{font:normal clamp(38px,6vw,62px)/1.04 Georgia;letter-spacing:-.035em;margin:28px 0 20px}
h2{font-size:clamp(29px,4vw,39px);border-top:1px solid #afc8be;padding-top:30px;margin-top:54px}
h3{margin:32px 0 8px;font-size:21px}a{color:#00695d;text-underline-offset:3px}a:hover{color:#aa421f}
video,img{max-width:100%;display:block;border-radius:8px;margin:14px 0}video{width:100%}
code,pre{font:14px/1.6 ui-monospace,Menlo,monospace;overflow-wrap:anywhere}
pre{background:#103733;color:#effaf7;padding:17px;white-space:pre-wrap;border-radius:8px;margin:10px 0 18px}
details pre{background:#e5efeb;color:#173b39}summary{cursor:pointer;color:#00695d;font-size:14px;padding:5px 0}
table{border-collapse:collapse;font-size:15px;white-space:nowrap;width:100%}td,th{padding:12px 9px;border-bottom:1px solid #d6dfdb;text-align:right}
td:first-child,th:first-child{text-align:left}thead{background:#dcece7}article{overflow:auto}
li{margin-bottom:.45em}strong{color:#064f48}
</style><main><nav>ARMBENCH &nbsp; / &nbsp; APPLIED AI COOKBOOK</nav>''']
images = {
    "first-look.jpg": "The robot and green-and-white carton at the start of the transfer",
    "read-six.jpg": "Returned crop at 1.70 seconds showing the white carton beside the green panel",
}


for cell in notebook["cells"]:
    source = "".join(cell["source"])
    if cell["cell_type"] == "markdown":
        page.append(markdown(source))
        continue
    page.append("<details><summary>Show Python</summary><pre>" + escape(source) + "</pre></details>")
    outputs = cell["outputs"]
    assert outputs, "Run all cells and save first"
    for output in outputs:
        data = output.get("data", {})
        if "text" in output:
            page.append("<pre>" + escape("".join(output["text"])) + "</pre>")
        elif "text/markdown" in data:
            page.append("<article>" + markdown("".join(data["text/markdown"])) + "</article>")
        elif "image/jpeg" in data:
            name = next(key for key in images if key in source)
            path = Path("demo/images") / name
            assert path.read_bytes() == base64.b64decode(data["image/jpeg"])
            if len(outputs) == 1:
                page.append('<img alt="White carton angled away from green panel at 1.70 seconds" src="data:image/jpeg;base64,' + data["image/jpeg"] + '">')
        elif "text/html" in data:
            video = "".join(data["text/html"])
            assert video.startswith("<video ")
            page.append(video.replace("<video ", '<video preload="none" poster="demo/images/first-look.jpg" playsinline '))
        else:
            raise ValueError("Unexpected notebook output")
# The rendered companion lives one level below the runnable notebook.
page = [part.replace('href="docs/', 'href="').replace('href="demo/', 'href="../demo/')
        .replace('href="bench/', 'href="../bench/').replace('src="demo/', 'src="../demo/')
        .replace('poster="demo/', 'poster="../demo/')
        .replace('href="results/', 'href="../results/') for part in page]
Path("docs/cookbook.html").write_text("\n".join(page) + "</main></html>")
