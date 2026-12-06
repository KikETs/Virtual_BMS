"""Check the registration log: every SHA-256 listed in REGISTRY.md must be the hash of a prefix of
experiment-design.md, because supplements were only ever appended to the end of the file.
For each registry line the script reports the byte length of the matching prefix and the last supplement heading
inside that prefix. A hash with no matching prefix means the text before that point was edited after registration.
Usage: python verify_registry.py <experiment-design.md> <REGISTRY.md>"""
import hashlib
import re
import sys


def main(design_path, registry_path):
    sys.stdout.reconfigure(encoding="utf-8")
    data = open(design_path, "rb").read()
    rows = []
    for line in open(registry_path, encoding="utf-8"):
        m = re.search(r"SHA-256 ([0-9a-f]{64})", line)
        if m:
            rows.append((line.split("|")[1].strip(), m.group(1)))
    wanted = {h: i for i, (_, h) in enumerate(rows)}
    found = {}
    h = hashlib.sha256()
    if h.copy().hexdigest() in wanted:
        found[h.copy().hexdigest()] = 0
    for n in range(len(data)):
        h.update(data[n:n + 1])
        d = h.copy().hexdigest()
        if d in wanted:
            found[d] = n + 1
    heads = [(m.start(), m.group(0).decode("utf-8", "replace").strip())
             for m in re.finditer(rb"\n#+ [^\n]*", data)]
    # Documented exception (REGISTRY.md, 2026-12-04 03:29): a newline was inserted before the heading of supplement 27
    # one minute after it was appended. For hashes without a matching prefix, test the file with one newline removed
    # directly before a heading.
    fixed = {}
    for digest in set(wanted) - set(found):
        for s, title in heads:
            alt = data[:s] + data[s + 1:]
            g = hashlib.sha256(alt[:s])
            for n in range(s, len(alt)):
                g.update(alt[n:n + 1])
                if g.copy().hexdigest() == digest:
                    fixed[digest] = (n + 1, title)
                    break
            if digest in fixed:
                break
    ok = 0
    for stamp, digest in rows:
        if digest in fixed:
            ok += 1
            end, title = fixed[digest]
            print(f"OK*   {stamp}  prefix {end:7d} B  of the file without the newline before: {title}")
        elif digest in found:
            ok += 1
            end = found[digest]
            last = [t for s, t in heads if s < end]
            print(f"OK    {stamp}  prefix {end:7d} B  last heading: {last[-1] if last else '-'}")
        else:
            print(f"FAIL  {stamp}  {digest}: no prefix of the file has this hash")
    print(f"{ok}/{len(rows)} registry hashes match a prefix of {design_path} ({len(data)} B)")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
