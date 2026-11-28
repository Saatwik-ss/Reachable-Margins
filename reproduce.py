"""Run the complete archived-data analysis, regenerate measurements, or compare runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data"
NAMES = ("pilot.json", "atomic.json", "swapped.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_archive():
    for directory in (ARCHIVE, ROOT/"diagnostics"):
        for line in (directory/"SHA256SUMS").read_text(encoding="ascii").splitlines():
            expected, name = line.split()
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Archive checksum mismatch for {directory.name}/{name}")


def verify_checkpoint(directory):
    for line in (ROOT/"environment"/"checkpoint.sha256").read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        with (directory/name).open("rb") as stream:
            actual = hashlib.file_digest(stream,"sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Local checkpoint checksum mismatch for {name}")


def run(script, *args, env=None):
    subprocess.run([sys.executable, str(ROOT/"experiments"/script), *map(str,args)], check=True, env=env)


def compare(candidate):
    """Exact comparison of parsed values. Report the first differing path per file."""
    def difference(a,b,path):
        if type(a) is not type(b):
            return f"{path}: {type(a).__name__} versus {type(b).__name__}"
        if isinstance(a,dict):
            if set(a)!=set(b):
                return f"{path}: different keys"
            pairs = ((k,a[k],b[k]) for k in a)
        elif isinstance(a,list):
            if len(a)!=len(b):
                return f"{path}: {len(a)} versus {len(b)} entries"
            pairs = ((k,x,y) for k,(x,y) in enumerate(zip(a,b)))
        else:
            return None if a==b else f"{path}: {a!r} versus {b!r}"
        for k,x,y in pairs:
            diff = difference(x,y,f"{path}/{k}")
            if diff:
                return diff
        return None

    differences = []
    for name in NAMES:
        original, rerun = load(ARCHIVE/name), load(candidate/name)
        if isinstance(original, dict):
            if name == "pilot.json":
                original.setdefault("panel","initial")
                rerun.setdefault("panel","initial")
            for k in ("device","torch","python","transformers"):
                old, new = original.pop(k), rerun.pop(k)
                if old != new:
                    print(f"{name} environment: {k} changed from {old} to {new}")
        diff = difference(original,rerun,name)
        if diff:
            differences.append(diff)
        else:
            print(f"{name}: exact match for experimental settings and all saved measurements")
    if differences:
        raise ValueError("\n".join(differences))


def analyze(data, output):
    if data.resolve() == output.resolve() or ARCHIVE.resolve() in (output.resolve(), *output.resolve().parents):
        raise ValueError("Choose separate directories for inputs and results.")
    output.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, MARGINS_DATA=str(data.resolve()), MARGINS_RESULTS=str(output.resolve()),
               MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", SOURCE_DATE_EPOCH="0")
    for script in ("extract.py","figures.py","historical_figure.py","report.py"):
        run(script,env=env)
    with (output/"analysis.txt").open("w",encoding="utf-8",newline="\n") as log:
        for script,args in (("analyze.py",[data/"pilot.json"]),("analyze.py",[data/"atomic.json"]),
                            ("transfer.py",[]),("order_summary.py",[])):
            result = subprocess.run([sys.executable,str(ROOT/"experiments"/script),*map(str,args)],
                                    check=True,capture_output=True,text=True,encoding="utf-8",env=env)
            log.write(result.stdout)
    if data.resolve() == ARCHIVE.resolve():
        run("verify.py",env=env)
    print(f"Results written to {output.resolve()}")


def manuscript(results):
    with tempfile.TemporaryDirectory() as staging:
        build = Path(staging)
        for name in ("silver.pdf","pilot-summary.pdf"):
            shutil.copy2(results/name,build/name)
        shutil.copy2(ROOT/"paper"/"reachable-margins.tex",build)
        subprocess.run(["tectonic","reachable-margins.tex"],cwd=build,check=True)
        shutil.copy2(build/"reachable-margins.pdf",results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    analysis = sub.add_parser("analyze",help="recompute the tables, figures and results PDF on CPU")
    analysis.add_argument("--data",type=Path,default=ARCHIVE)
    analysis.add_argument("--out",type=Path,default=ROOT/"results")
    collect = sub.add_parser("collect",help="generate both panels and the paired order control")
    collect.add_argument("--out",type=Path,required=True)
    collect.add_argument("--checkpoint",help="optional directory containing the pinned snapshot")
    match = sub.add_parser("compare",help="compare a fresh collection against all archived numerical fields")
    match.add_argument("directory",type=Path)
    paper = sub.add_parser("paper",help="compile the illustrated manuscript using the generated figures")
    paper.add_argument("--results",type=Path,default=ROOT/"results")
    options = parser.parse_args()
    verify_archive()
    if options.command == "analyze":
        analyze(options.data,options.out)
    elif options.command == "paper":
        manuscript(options.results)
    elif options.command == "compare":
        compare(options.directory)
    else:
        dst = options.out.resolve()
        if options.checkpoint:
            verify_checkpoint(Path(options.checkpoint))
        if dst == ARCHIVE.resolve() or any((dst/n).exists() for n in NAMES):
            raise FileExistsError("Use a new output directory for a fresh collection.")
        dst.mkdir(parents=True,exist_ok=True)
        flags = ["--checkpoint",options.checkpoint] if options.checkpoint else []
        for panel,file in (("initial","pilot.json"),("atomic","atomic.json")):
            run("qwen_pilot.py","--panel",panel,"--output",dst/file,*flags)
        run("order.py","--input",dst/"atomic.json","--output",dst/"swapped.json",*flags)
        compare(dst)


if __name__=="__main__":
    main()
