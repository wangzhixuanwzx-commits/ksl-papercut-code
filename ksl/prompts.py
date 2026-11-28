"""Layered prompts built by fixed rules from sourced symbol entries.

Nothing is written by hand except the subject description. Every other phrase comes from a table of entries, and
each entry carries its source.

Layers
  L0  subject                 "A paper cutting of <subject>."
  L1  + style sentence
  L2  + symbol layer          up to K_SYMBOL visible features of the motifs of the design
  L3  + meaning layer         one folk-meaning phrase, if the motifs have one
  LX  mismatched control      as L3, with the symbol and meaning phrases of another design

Entry table (CSV), one row per entry:
  motif        the motif the entry describes, e.g. "pomegranate"; use "dot" for the general dot pattern
  layer        "symbol" (visible feature) or "meaning" (folk meaning)
  phrase       the English phrase that enters the prompt
  source_type  "catalogue", "song" or "commentary"; used for ranking in this order
  support      number of records that mention the feature (higher ranks first)
  order        position inside the source text (lower ranks first)
  source       book and page, or song title; kept with every phrase that is used

Selection rule for the symbol layer: entries of the motifs of the design, ranked by (position of the motif in the
design's motif list, source type, support descending, order). At most MAX_PER_MOTIF phrases per motif, or one per
motif when the design lists K_SYMBOL or more motifs. Slots that are left are filled with dot-pattern entries.
"""
import csv

K_SYMBOL, MAX_PER_MOTIF = 4, 2
SOURCE_RANK = {"catalogue": 0, "song": 1, "commentary": 2}

# Short version: used with the SDXL family, whose CLIP text encoder reads at most 77 tokens.
STYLE_SHORT = "Ku Shulan pasted-paper style, flat bright paper colours, black paper outlines"
# Descriptive version: used with Qwen-Image and FLUX.1-dev, which were not trained on the style.
STYLE_LONG = ("Ku Shulan colour pasted-paper style, layers of brightly coloured paper pasted together, flat solid "
              "colour areas in red, yellow, pink, green and blue-black, every shape outlined by black paper, "
              "plain white background")
NEGATIVE = "photo, gradient, shading, 3d render, text, watermark"


def read_entries(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        r["support"] = int(r.get("support") or 1)
        r["order"] = int(r.get("order") or 0)
    return rows


def pick(entries, motifs, layer, k):
    """Choose up to k entries of one layer for a design whose motifs are listed in priority order."""
    cands = []
    for r in entries:
        if r["layer"] == layer and r["motif"] in motifs:
            cands.append((motifs.index(r["motif"]), SOURCE_RANK.get(r["source_type"], 9), -r["support"], r["order"], r))
    if layer == "symbol":   # the dot pattern suits every motif and fills the slots that are left
        for r in entries:
            if r["layer"] == "symbol" and r["motif"] == "dot" and "dot" not in motifs:
                cands.append((99, SOURCE_RANK.get(r["source_type"], 9), -r["support"], r["order"], r))
    cands.sort(key=lambda c: c[:4])
    out, seen, per_motif = [], set(), {}
    for c in cands:
        r = c[4]
        cap = MAX_PER_MOTIF if c[0] == 99 or len(motifs) < k else 1
        if r["phrase"].lower() in seen or per_motif.get(r["motif"], 0) >= cap:
            continue
        seen.add(r["phrase"].lower())
        per_motif[r["motif"]] = per_motif.get(r["motif"], 0) + 1
        out.append(r)
        if len(out) == k:
            break
    return out


def join(*parts):
    return "A paper cutting of " + ", ".join(p for p in parts if p) + "."


def build(entries, subject, motifs, other_motifs=None, style=STYLE_SHORT):
    """Return (prompts, used): the prompt of every layer and the entries behind the symbol and meaning layers.

    other_motifs: motifs of a design of another category, for the mismatched control LX (optional).
    """
    sym, mean = pick(entries, motifs, "symbol", K_SYMBOL), pick(entries, motifs, "meaning", 1)
    st, mt = ", ".join(r["phrase"] for r in sym), (mean[0]["phrase"] if mean else "")
    prompts = {"L0": join(subject), "L1": join(subject, style), "L2": join(subject, style, st),
               "L3": join(subject, style, st, mt)}
    if other_motifs:
        osym, omean = pick(entries, other_motifs, "symbol", K_SYMBOL), pick(entries, other_motifs, "meaning", 1)
        prompts["LX"] = join(subject, style, ", ".join(r["phrase"] for r in osym), omean[0]["phrase"] if omean else "")
    return prompts, sym + mean
