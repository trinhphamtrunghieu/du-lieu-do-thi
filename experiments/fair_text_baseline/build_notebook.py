"""Sinh fair_text_baseline.ipynb từ fair_text_baseline.py (tách cell theo dấu '# %%')."""
import json, re
from pathlib import Path
here = Path(__file__).resolve().parent
src = (here / "fair_text_baseline.py").read_text()
cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = chunk.partition("\n")
    if head.strip() == "[markdown]":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(dict(cell_type="markdown", metadata={}, source=text))
    else:
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=body.strip("\n")))
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                        language_info=dict(name="python")))
(here / "fair_text_baseline.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(len(cells), "cell")
