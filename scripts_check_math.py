import re, glob
from collections import defaultdict

def strip_comments(txt):
    return re.sub(r'(?<!\\)%.*', '', txt)

def collect_inputs(top_files, seen=None):
    if seen is None: seen = set()
    for fn in top_files:
        if fn in seen: continue
        seen.add(fn)
        try: txt = strip_comments(open(fn, encoding='utf-8', errors='ignore').read())
        except: continue
        for m in re.finditer(r'\\input\{([^}]+)\}', txt):
            path = m.group(1).strip()
            if not path.endswith('.tex'): path = path + '.tex'
            base = fn.replace('\\','/').rsplit('/',1)[0]
            if path.startswith('..'):
                resolved = base + '/' + path
                parts = resolved.split('/'); stack = []
                for p in parts:
                    if p == '..' and stack: stack.pop()
                    elif p not in ('.',''): stack.append(p)
                resolved = '/'.join(stack)
            else:
                resolved = base + '/' + path if not path.startswith(base) else path
            resolved = resolved.replace('\\', '/')
            collect_inputs([resolved], seen)
    return seen

main_top = [f for f in glob.glob('paper/*.tex') if 'online_supplement' not in f and 'additional_online_material' not in f]
os_top = ['paper/online_supplement.tex']
main_reach = collect_inputs(main_top)
os_reach = collect_inputs(os_top)

# For each reachable file, scan for math environments and label positions
NUMBERED_ENVS = ['equation', 'align', 'gather', 'multline', 'eqnarray', 'flalign']
UNNUMBERED_ENVS = ['equation\\*', 'align\\*', 'gather\\*', 'multline\\*', 'displaymath', 'eqnarray\\*']

def scan_math(files, side):
    labels = {}  # eq_label -> (file, env, is_starred)
    for fn in files:
        try: txt = strip_comments(open(fn, encoding='utf-8', errors='ignore').read())
        except: continue
        # Find all math environments with their content
        # patterns for numbered
        for env in NUMBERED_ENVS:
            pat = re.compile(r'\\begin\{' + env + r'\}(.*?)\\end\{' + env + r'\}', re.DOTALL)
            for m in pat.finditer(txt):
                body = m.group(1)
                for lm in re.finditer(r'\\label\{(eq:[^}]+)\}', body):
                    labels[lm.group(1)] = (fn, env, False)
        # patterns for unnumbered (starred)
        for env in UNNUMBERED_ENVS:
            pat = re.compile(r'\\begin\{' + env + r'\}(.*?)\\end\{' + env + r'\}', re.DOTALL)
            for m in pat.finditer(txt):
                body = m.group(1)
                for lm in re.finditer(r'\\label\{(eq:[^}]+)\}', body):
                    labels[lm.group(1)] = (fn, env, True)
        # \[ ... \] display style
        for m in re.finditer(r'\\\[(.*?)\\\]', txt, re.DOTALL):
            body = m.group(1)
            for lm in re.finditer(r'\\label\{(eq:[^}]+)\}', body):
                labels[lm.group(1)] = (fn, '\\[ ... \\]', True)
        # $$ ... $$ style
        for m in re.finditer(r'\$\$(.*?)\$\$', txt, re.DOTALL):
            body = m.group(1)
            for lm in re.finditer(r'\\label\{(eq:[^}]+)\}', body):
                labels[lm.group(1)] = (fn, '$$', True)
    return labels

main_eqs = scan_math(main_reach, 'main')
os_eqs = scan_math(os_reach, 'os')

# Collect all \eqref and \ref{eq:*} usages
def collect_eqrefs(files):
    d = defaultdict(list)
    for fn in files:
        try: txt = strip_comments(open(fn, encoding='utf-8', errors='ignore').read())
        except: continue
        for m in re.finditer(r'\\eqref\{([^}]+)\}', txt):
            for k in m.group(1).split(','):
                d[k.strip()].append(fn)
        for m in re.finditer(r'\\ref\{(eq:[^}]+)\}', txt):
            for k in m.group(1).split(','):
                d[k.strip()].append(fn)
        # also OS- prefix
        for m in re.finditer(r'\\(?:eqref|ref)\{(OS-eq:[^}]+)\}', txt):
            d[m.group(1)].append(fn)
    return d

main_eqrefs = collect_eqrefs(main_reach)
os_eqrefs = collect_eqrefs(os_reach)

print("=" * 70)
print("=== MAIN eq labels + envs ===")
for k, (fn, env, star) in sorted(main_eqs.items()):
    tag = " ⚠️UNNUMBERED" if star else ""
    print(f"  {k:35s}  {env:15s}{tag}   in {fn.rsplit('/',1)[-1]}")

print("\n" + "=" * 70)
print("=== OS eq labels + envs ===")
for k, (fn, env, star) in sorted(os_eqs.items()):
    tag = " ⚠️UNNUMBERED" if star else ""
    print(f"  {k:35s}  {env:15s}{tag}   in {fn.rsplit('/',1)[-1]}")

print("\n" + "=" * 70)
print("=== ISSUE A: labels IN UNNUMBERED envs BUT REFERENCED ===")
all_refs = set(main_eqrefs) | set(os_eqrefs)
for k, (fn, env, star) in main_eqs.items():
    if star and (k in all_refs or ('OS-'+k) in all_refs):
        print(f"  ❌ {k} in unnumbered {env}  ({fn.rsplit('/',1)[-1]})  refs={len(main_eqrefs[k])+len(os_eqrefs[k])}")
for k, (fn, env, star) in os_eqs.items():
    if star and (k in all_refs or ('OS-'+k) in all_refs):
        print(f"  ❌ OS-side {k} in unnumbered {env}  ({fn.rsplit('/',1)[-1]})  refs={len(main_eqrefs[k])+len(os_eqrefs[k])}")

print("\n" + "=" * 70)
print("=== ISSUE B: DEAD eq labels (labeled but never \\eqref'd) ===")
print("MAIN side:")
for k, (fn, env, star) in main_eqs.items():
    is_ref_main = k in main_eqrefs
    is_ref_os_pref = ('OS-'+k) in os_eqrefs
    is_ref_os_bare = k in os_eqrefs
    if not (is_ref_main or is_ref_os_pref or is_ref_os_bare):
        tag = " (unnumbered)" if star else ""
        print(f"  ⚠️ {k}{tag}   in {fn.rsplit('/',1)[-1]}")
print("OS side:")
for k, (fn, env, star) in os_eqs.items():
    is_ref_os = k in os_eqrefs
    is_ref_main = k in main_eqrefs
    if not (is_ref_os or is_ref_main):
        tag = " (unnumbered)" if star else ""
        print(f"  ⚠️ {k}{tag}   in {fn.rsplit('/',1)[-1]}")

print("\n" + "=" * 70)
print("=== ISSUE C: UNDEFINED \\eqref (referenced but no label) ===")
print("MAIN side:")
for k in main_eqrefs:
    if k.startswith('OS-'):
        bare = k[3:]
        if bare not in os_eqs:
            print(f"  ❌ OS-prefixed \\eqref{{{k}}} -> no OS label")
    elif k not in main_eqs and k not in os_eqs:
        print(f"  ❌ MAIN \\eqref{{{k}}}  used in {main_eqrefs[k][0].rsplit('/',1)[-1]}")
print("OS side:")
for k in os_eqrefs:
    if k.startswith('OS-'): continue  # OS shouldn't self-prefix
    if k not in os_eqs and k not in main_eqs:
        print(f"  ❌ OS \\eqref{{{k}}}  used in {os_eqrefs[k][0].rsplit('/',1)[-1]}")

print("\n" + "=" * 70)
print("=== Cite-key collision: same eq label defined in BOTH main and OS ===")
overlap = set(main_eqs) & set(os_eqs)
for k in sorted(overlap):
    print(f"  ⚠️ {k}   main={main_eqs[k][0].rsplit('/',1)[-1]}   os={os_eqs[k][0].rsplit('/',1)[-1]}")
