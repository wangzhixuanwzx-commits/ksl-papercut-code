"""Run the input-side workflow on the toy example. CPU only, a few seconds, no model download.

  python run_demo.py

Writes to outputs/:
  toy_flower_thin.png, toy_flower_thick.png   the two outlines (2 px and 6 px)
  prompts.json                                the layered prompts L0-L3 and LX, with the entries behind them
and prints the structural metrics of a self-check (the thick outline scored against the thin outline).
To score a generated image, see `python score.py --help`.
"""
import json
from pathlib import Path

from ksl import metrics, outline, prompts

P = Path(__file__).resolve().parent
OUT = P / "outputs"
OUT.mkdir(exist_ok=True)
src = P / "examples" / "toy_flower.png"
if not src.exists():
    import runpy
    runpy.run_path(str(P / "examples" / "make_example.py"))

# 1. outline extraction and thickening
thin, thick = outline.extract(src)
outline.to_image(thin).save(OUT / "toy_flower_thin.png")
outline.to_image(thick).save(OUT / "toy_flower_thick.png")
print("closed regions: thin", len(outline.closed_regions(thin)[0]), "| thick", len(outline.closed_regions(thick)[0]),
      "| gap ratio", round(outline.gap_ratio(thin, thick), 3))

# 2. layered prompts from the entry table
entries = prompts.read_entries(P / "examples" / "example_entries.csv")
built, used = prompts.build(entries, subject="a flower with a stem and two leaves", motifs=["flower"], other_motifs=["bird"])
(OUT / "prompts.json").write_text(json.dumps(
    {"prompts": built, "entries_used": [{k: r[k] for k in ("motif", "layer", "phrase", "source")} for r in used]},
    ensure_ascii=False, indent=1), encoding="utf-8")
for level, text in built.items():
    print(level, "|", text)

# 3. structural metrics (self-check: the thick outline against the thin outline)
m = metrics.structure(OUT / "toy_flower_thick.png", OUT / "toy_flower_thin.png")
print({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})
print("outputs written to", OUT)
