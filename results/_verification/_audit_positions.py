"""Position audit v2 — request D compliance.

Checks:
  A) Every figure/table label has >=1 body \ref (zero-orphan)
  B) First body \ref of each figure precedes \begin{figure} of that label
  C) No `\input{...table*}` immediately adjacent to `\begin{figure}` (must
     have >=1 non-empty prose line between).
"""
import re, os, sys
from pathlib import Path

PAPER = Path(r"D:/VIVIVI论文SCI（20260910H）/QCLAW之SCI之傅立叶（20260725）/submission_v3_0/paper")

MAIN_ROOT = "ftei_econometrica.tex"
OS_ROOT = "online_supplement.tex"

INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\{((?:fig|tab):[^}]+)\}")
REF_RE = re.compile(r"\\(?:ref|autoref|Cref|cref|eqref)\{((?:fig|tab):[^}]+)\}")
BEGIN_FIG = re.compile(r"\\begin\{figure\}")
END_FIG = re.compile(r"\\end\{figure\}")
BEGIN_TAB = re.compile(r"\\begin\{table\}")

def expand(root_relpath, cwd, visited=None):
    """Return concatenated (line, source_file, absline) tuples DFS through \input."""
    if visited is None: visited = set()
    path = (cwd / root_relpath).resolve()
    # try adding .tex if missing
    if not path.exists() and not path.name.endswith(".tex"):
        path = path.with_suffix(".tex")
    if not path.exists():
        return []
    if str(path) in visited: return []
    visited.add(str(path))
    out = []
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    for i, ln in enumerate(lines, start=1):
        m = INPUT_RE.search(ln)
        # skip inputs that are commented
        stripped = ln.lstrip()
        if stripped.startswith("%"):
            out.append((ln, str(path), i))
            continue
        if m:
            sub = m.group(1).strip()
            out.extend(expand(sub, path.parent, visited))
        else:
            out.append((ln, str(path), i))
    return out

def audit(root):
    stream = expand(root, PAPER)
    # index each line with global position idx
    labels = {}       # label -> (globalidx, source, srcline)
    refs = {}         # label -> list of globalidx
    fig_begin_end = []  # list of (label_if_any, begin_idx, end_idx)
    open_fig = None
    for gi, (ln, src, srcline) in enumerate(stream):
        if BEGIN_FIG.search(ln):
            open_fig = {"begin": gi, "label": None, "src": src}
        if END_FIG.search(ln) and open_fig is not None:
            open_fig["end"] = gi
            fig_begin_end.append(open_fig)
            open_fig = None
        for m in LABEL_RE.finditer(ln):
            lbl = m.group(1)
            labels[lbl] = (gi, src, srcline)
            if open_fig is not None and open_fig["label"] is None:
                open_fig["label"] = lbl
        for m in REF_RE.finditer(ln):
            lbl = m.group(1)
            refs.setdefault(lbl, []).append(gi)

    # A) zero-ref labels
    orphans = [l for l in labels if l not in refs]
    # B) forward-figure (first ref AFTER \begin{figure})
    forward_figs = []
    for fig in fig_begin_end:
        lbl = fig["label"]
        if lbl is None: continue
        refs_here = refs.get(lbl, [])
        if not refs_here: continue
        first_ref = min(refs_here)
        if first_ref > fig["begin"]:
            forward_figs.append((lbl, first_ref, fig["begin"], fig["src"]))

    # C) adjacency: figure begin directly after \input{...table*...} with no prose in between
    adj_violations = []
    for fig in fig_begin_end:
        gi_begin = fig["begin"]
        # walk back to find preceding non-blank, non-comment line
        j = gi_begin - 1
        found_input_table = False
        prose_between = False
        while j >= 0:
            ln = stream[j][0].strip()
            if ln == "" or ln.startswith("%"):
                j -= 1; continue
            m = INPUT_RE.search(ln)
            if m and "table" in m.group(1).lower():
                found_input_table = True
                break
            if BEGIN_TAB.search(ln):
                found_input_table = True
                break
            if BEGIN_FIG.search(ln) or END_FIG.search(ln):
                break
            # else it's prose
            prose_between = True
            break
        if found_input_table and not prose_between:
            adj_violations.append((fig["label"], gi_begin, fig["src"]))

    return {
        "labels_defined": len(labels),
        "refs_seen": sum(len(v) for v in refs.values()),
        "orphans": orphans,
        "forward_figs": forward_figs,
        "adjacency_violations": adj_violations,
        "figure_count": len(fig_begin_end),
    }

for name, root in [("MAIN", MAIN_ROOT), ("OS", OS_ROOT)]:
    print(f"\n=== {name} ({root}) ===")
    r = audit(root)
    print(f"  labels defined       : {r['labels_defined']}")
    print(f"  figures defined      : {r['figure_count']}")
    print(f"  refs seen (int)      : {r['refs_seen']}")
    print(f"  ORPHANS (zero-ref)   : {len(r['orphans'])}  {r['orphans']}")
    print(f"  FORWARD FIGURES      : {len(r['forward_figs'])}")
    for lbl, fr, bg, src in r["forward_figs"]:
        print(f"     {lbl}: first ref at global-idx {fr}, figure begins at {bg}  ({os.path.basename(src)})")
    print(f"  TABLE-FIG ADJACENCY  : {len(r['adjacency_violations'])}")
    for lbl, gi, src in r["adjacency_violations"]:
        print(f"     figure {lbl} @ global-idx {gi} ({os.path.basename(src)}) has no prose between preceding table input and \\begin{{figure}}")
