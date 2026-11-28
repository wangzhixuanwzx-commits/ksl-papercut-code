"""Score one generated image against its input outline.

  python score.py GENERATED.png OUTLINE_THIN.png

Prints edge precision, edge recall, edge F1 and region closure (see ksl/metrics.py).
"""
import sys

from ksl import metrics

if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
    sys.exit(__doc__)
m = metrics.structure(sys.argv[1], sys.argv[2])
for k, v in m.items():
    print(f"{k:18s} {v:.3f}" if isinstance(v, float) else f"{k:18s} {v}")
