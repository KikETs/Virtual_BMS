"""Assemble the public release of the virtual BMS paper 1 (code, registration log, results, generated packs).
Output (D:\\VirtualBMS_release):
  github\\  repository content: README.md, LICENSE, requirements.txt, py\\, board\\, registration\\
  zenodo\\  upload files: code_and_registration.zip (= github\\), results.zip, one zip per pack set, README.md,
            SHA256SUMS.txt
Excluded on purpose: the public raw data sets (data\\), the defective first pack set (results\\packs_v1_defect,
supplement 11), the virtual environment, backups (*.bak, figs\\v72_backup) and caches.
Usage: C:\\Python\\python.exe make_release.py [--readme-only]"""
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = r"D:\VirtualBMS"
DESIGN = r"C:\Users\yyy25\Desktop\VirtualBMS\docs\design"
OUT = r"D:\VirtualBMS_release"
GH, ZN = os.path.join(OUT, "github"), os.path.join(OUT, "zenodo")
HERE = os.path.dirname(os.path.abspath(__file__))
PACKS = [("packs", "packs_E1.zip"), ("packs_b", "packs_E2.zip"), ("packs_v3", "packs_v3_E3_E5.zip"),
         ("packs_v4", "packs_v4_E4.zip"), ("packs_v5", "packs_v5_E6.zip")]
SKIP_RESULTS = {p for p, _ in PACKS} | {"packs_v1_defect"}
REG_FILES = ["experiment-design.md", "REGISTRY.md", "research-plan.md"]


def skip(path):
    p = path.replace("/", "\\")
    return (p.endswith(".bak") or "__pycache__" in p or "\\v72_backup" in p or p.endswith(".pyc"))


def copytree(src, dst):
    for d, _, files in os.walk(src):
        for f in files:
            s = os.path.join(d, f)
            if skip(s):
                continue
            t = os.path.join(dst, os.path.relpath(s, src))
            os.makedirs(os.path.dirname(t), exist_ok=True)
            shutil.copy2(s, t)


def zipdir(src, zpath, arcroot, exclude=()):
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d, dirs, files in os.walk(src):
            if d == src:
                dirs[:] = [x for x in dirs if x not in exclude]
            for f in sorted(files):
                s = os.path.join(d, f)
                if skip(s) or (d == src and f in exclude):
                    continue
                z.write(s, os.path.join(arcroot, os.path.relpath(s, src)))
                n += 1
    print(f"{os.path.basename(zpath)}: {n} files, {os.path.getsize(zpath) / 2**20:.1f} MB", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def refresh_readme():
    """Copy the README again and rebuild only the code archive and the checksum list (pack archives unchanged)."""
    for d in (GH, ZN):
        shutil.copy2(os.path.join(HERE, "release", "README.md"), os.path.join(d, "README.md"))
    for f in ("make_release.py", "release/README.md"):
        shutil.copy2(os.path.join(HERE, f), os.path.join(GH, "py", f))
    zipdir(GH, os.path.join(ZN, "code_and_registration.zip"), "virtual-bms-paper1")
    write_sums()


def write_sums():
    with open(os.path.join(ZN, "SHA256SUMS.txt"), "w", newline="\n") as f:
        for name in sorted(os.listdir(ZN)):
            if name != "SHA256SUMS.txt":
                f.write(f"{sha256(os.path.join(ZN, name))}  {name}\n")
    print("done", flush=True)


def main():
    if "--readme-only" in sys.argv:
        return refresh_readme()
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(GH)
    os.makedirs(ZN)
    copytree(os.path.join(ROOT, "py"), os.path.join(GH, "py"))
    copytree(os.path.join(ROOT, "board"), os.path.join(GH, "board"))
    os.makedirs(os.path.join(GH, "registration"))
    for f in REG_FILES:
        shutil.copy2(os.path.join(DESIGN, f), os.path.join(GH, "registration", f))
    for f in ("README.md", "LICENSE"):
        shutil.copy2(os.path.join(HERE, "release", f), os.path.join(GH, f))
    req = subprocess.run([os.path.join(ROOT, ".venv", "Scripts", "python.exe"), "-m", "pip", "freeze"],
                         capture_output=True, text=True, check=True).stdout
    open(os.path.join(GH, "requirements.txt"), "w", newline="\n").write(
        "# Python 3.12.6 virtual environment used for all simulations and evaluations (pip freeze).\n"
        "# Figures: matplotlib 3.9.2 with numpy 2.2.6 (separate interpreter).\n" + req)
    print("github\\ assembled", flush=True)

    zipdir(GH, os.path.join(ZN, "code_and_registration.zip"), "virtual-bms-paper1")
    zipdir(os.path.join(ROOT, "results"), os.path.join(ZN, "results.zip"), "results", exclude=SKIP_RESULTS)
    for folder, name in PACKS:
        zipdir(os.path.join(ROOT, "results", folder), os.path.join(ZN, name), os.path.join("results", folder))
    shutil.copy2(os.path.join(HERE, "release", "README.md"), os.path.join(ZN, "README.md"))
    write_sums()


if __name__ == "__main__":
    sys.exit(main())
