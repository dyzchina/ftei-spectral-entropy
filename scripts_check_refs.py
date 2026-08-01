import re, glob, os
from collections import defaultdict

def scan(files):
    labels, refs, eqrefs, os_refs = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for fn in files:
        try: txt = open(fn, encoding='utf-8', errors='ignore').read()
        except: continue
        # strip comments: any % not preceded by backslash, to end of line
        txt = re.sub(r'(?<!\\)%.*', '', txt)
        for m in re.finditer(r'\\label\{([^}]+)\}', txt):
            labels[m.group(1)].append(fn)
        for m in re.finditer(r'\\(?:auto)?ref\{([^}]+)\}', txt):
            for k in m.group(1).split(','):
                k = k.strip()
                if k.startswith('OS-'):
                    os_refs[k].append(fn)
                else:
                    refs[k].append(fn)
        for m in re.finditer(r'\\eqref\{([^}]+)\}', txt):
            eqrefs[m.group(1).strip()].append(fn)
    return labels, refs, eqrefs, os_refs

main_files = [f for f in glob.glob('paper/*.tex') if 'online_supplement' not in f and 'additional_online_material' not in f]
main_files += glob.glob('results/**/tables/*.tex', recursive=True)
os_files = ['paper/online_supplement.tex'] + glob.glob('results/**/tables/*.tex', recursive=True)

main_L, main_R, main_ER, main_OSR = scan(main_files)
os_L, os_R, os_ER, os_OSR = scan(os_files)

print("=== MAIN SIDE ===")
print("labels:", len(main_L), " refs:", len(main_R), " eqrefs:", len(main_ER), " OS-refs:", len(main_OSR))
undef_main = [k for k in main_R if k not in main_L]
undef_main_eq = [k for k in main_ER if k not in main_L]
print("\nUndefined \\ref on main side:", len(undef_main))
for k in sorted(undef_main): print(f"  - \\ref{{{k}}}   from {main_R[k][0]}")
print("\nUndefined \\eqref on main side:", len(undef_main_eq))
for k in sorted(undef_main_eq): print(f"  - \\eqref{{{k}}}   from {main_ER[k][0]}")
undef_os_prefix = [k for k in main_OSR if k[3:] not in os_L]
print("\nUndefined OS-prefixed \\ref on main side (missing in OS):", len(undef_os_prefix))
for k in sorted(undef_os_prefix): print(f"  - \\ref{{{k}}}   from {main_OSR[k][0]}")

print("\n=== OS SIDE ===")
print("labels:", len(os_L), " refs:", len(os_R), " eqrefs:", len(os_ER), " OS-refs:", len(os_OSR))
undef_os = [k for k in os_R if k not in os_L and k not in main_L]
undef_os_eq = [k for k in os_ER if k not in os_L and k not in main_L]
print("\nUndefined \\ref on OS side (not found anywhere):", len(undef_os))
for k in sorted(undef_os): print(f"  - \\ref{{{k}}}   from {os_R[k][0]}")
print("\nUndefined \\eqref on OS side:", len(undef_os_eq))
for k in sorted(undef_os_eq): print(f"  - \\eqref{{{k}}}   from {os_ER[k][0]}")

all_main_refs = set(main_R) | set(main_ER)
all_os_refs = set(os_R) | set(os_ER) | set(k[3:] for k in main_OSR)
dead_main = [k for k in main_L if k not in all_main_refs and k not in all_os_refs]
print("\nDead labels on main side (never \\ref'd anywhere):", len(dead_main))
for k in sorted(dead_main): print(f"  - \\label{{{k}}}   in {main_L[k][0]}")

# 3. table/figure filename in \input matches to tab:/fig: label
# also collect what tables/figures are actually \input'd into main+OS
inp_main = set()
for fn in main_files:
    try: txt = open(fn, encoding='utf-8', errors='ignore').read()
    except: continue
    txt = re.sub(r'(?<!\\)%.*', '', txt)
    for m in re.finditer(r'\\input\{([^}]+)\}', txt):
        inp_main.add(m.group(1))
print("\n\nDistinct \\input'd tables from main-side files:", len(inp_main))
