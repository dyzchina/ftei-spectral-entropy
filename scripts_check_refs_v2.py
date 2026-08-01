import re, glob
from collections import defaultdict

def strip_comments(txt):
    return re.sub(r'(?<!\\)%.*', '', txt)

# Step 1: collect all \input'd tables from main and OS "top-level" files
main_top = [f for f in glob.glob('paper/*.tex') if 'online_supplement' not in f and 'additional_online_material' not in f]
os_top = ['paper/online_supplement.tex']

def collect_inputs(top_files, seen=None):
    """recursively collect all \\input files reachable from top_files"""
    if seen is None: seen = set()
    for fn in top_files:
        if fn in seen: continue
        seen.add(fn)
        try: txt = strip_comments(open(fn, encoding='utf-8', errors='ignore').read())
        except: continue
        for m in re.finditer(r'\\input\{([^}]+)\}', txt):
            path = m.group(1).strip()
            # resolve relative path
            if not path.endswith('.tex'): path = path + '.tex'
            # from paper/x.tex, \input{../results/foo} -> results/foo.tex
            base = fn.replace('\\','/').rsplit('/',1)[0]
            if path.startswith('..'):
                resolved = base + '/' + path
                # normalize
                parts = resolved.split('/')
                stack = []
                for p in parts:
                    if p == '..' and stack: stack.pop()
                    elif p not in ('.',''): stack.append(p)
                resolved = '/'.join(stack)
            else:
                resolved = base + '/' + path if not path.startswith(base) else path
            resolved = resolved.replace('\\', '/')
            collect_inputs([resolved], seen)
    return seen

main_reach = collect_inputs(main_top)
os_reach = collect_inputs(os_top)
print(f"Main-reachable files: {len(main_reach)}")
print(f"OS-reachable files: {len(os_reach)}")

# Step 2: collect labels defined in these reachable files
def collect(files, filt_label='tab:'):
    d = {}
    for fn in files:
        try: txt = strip_comments(open(fn, encoding='utf-8', errors='ignore').read())
        except: continue
        for m in re.finditer(r'\\label\{([^}]+)\}', txt):
            k = m.group(1)
            if k.startswith(filt_label):
                d[k] = fn
    return d

main_tabs = collect(main_reach, 'tab:')
os_tabs = collect(os_reach, 'tab:')
print(f"\nMain-side table labels (in reachable inputs): {len(main_tabs)}")
print(f"OS-side table labels (in reachable inputs): {len(os_tabs)}")

# Step 3: collect refs in reachable files
def collect_refs(files):
    r = set()
    for fn in files:
        try: txt = strip_comments(open(fn, encoding='utf-8', errors='ignore').read())
        except: continue
        for m in re.finditer(r'\\(?:auto)?ref\{([^}]+)\}', txt):
            for k in m.group(1).split(','):
                r.add(k.strip())
    return r

main_refs = collect_refs(main_reach)
os_refs = collect_refs(os_reach)
# OS also can \ref things without OS- prefix if xr both-way loaded; main also references OS labels via OS- prefix
os_refs_no_prefix = {k[3:] if k.startswith('OS-') else k for k in os_refs}
main_refs_no_prefix = {k[3:] if k.startswith('OS-') else k for k in main_refs}

# Step 4: find TABLE labels that are activated but NEVER referenced
# main activated tables never ref'd in main OR in OS
print("\n=== TABLE LABELS ACTIVATED IN MAIN BUT NEVER \\ref'd ===")
for lbl, fn in main_tabs.items():
    if lbl not in main_refs_no_prefix and lbl not in os_refs_no_prefix:
        print(f"  ⚠️ {lbl}    (in {fn})")

print("\n=== TABLE LABELS ACTIVATED IN OS BUT NEVER \\ref'd ===")
for lbl, fn in os_tabs.items():
    if lbl not in os_refs_no_prefix and lbl not in main_refs_no_prefix:
        print(f"  ⚠️ {lbl}    (in {fn})")

# Step 5: Also do same for figures
main_figs = collect(main_reach, 'fig:')
os_figs = collect(os_reach, 'fig:')
print(f"\nMain-side figure labels: {len(main_figs)}")
print(f"OS-side figure labels: {len(os_figs)}")
print("\n=== FIGURE LABELS ACTIVATED IN MAIN BUT NEVER \\ref'd ===")
for lbl, fn in main_figs.items():
    if lbl not in main_refs_no_prefix and lbl not in os_refs_no_prefix:
        print(f"  ⚠️ {lbl}    (in {fn})")
print("\n=== FIGURE LABELS ACTIVATED IN OS BUT NEVER \\ref'd ===")
for lbl, fn in os_figs.items():
    if lbl not in os_refs_no_prefix and lbl not in main_refs_no_prefix:
        print(f"  ⚠️ {lbl}    (in {fn})")

# Step 6: also check that ALL \input'd table filenames map to a real label
# and each \ref{tab:xxx} resolves to a real table in the reachable set
print("\n=== VERIFY: EVERY \\ref{tab:*} IN MAIN RESOLVES TO ACTIVATED TABLE ===")
for r in sorted(main_refs):
    if r.startswith('tab:') and r not in main_tabs and r not in os_tabs:
        print(f"  ❌ MAIN \\ref{{{r}}} has NO matching label in reachable files!")
print("\n=== VERIFY: EVERY \\ref{tab:*} IN OS RESOLVES ===")
for r in sorted(os_refs):
    key = r[3:] if r.startswith('OS-') else r
    if key.startswith('tab:') and key not in main_tabs and key not in os_tabs:
        print(f"  ❌ OS \\ref{{{r}}} (resolved={key}) has NO matching label!")
