"""Read benchmark inputs from pinned Git trees, independently of working tree edits."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Preserve different ISAs and versions paired with a particular compiler or hardware model.
REVISIONS = {
    "iris": ("saturn", "536774bd4c5e3bcd7813a4a0dc72fc87e5818532"),
    "saturn-pin": ("saturn", "de04946ac1ce878c79a4d6e74e493c5f440908e2"),
    "opu-fp8": ("saturn", "4956f75a04e9740df3edea1857fdc9960501d26a"),
    "vme-systolic-iris": ("saturn", "d253f773ad5b43b139ab6455803de312b99ea888"),
    "vme-mxfp8": ("saturn", "a49937a757b3c0c328e92a7f321689ab17752cf6"),
    "simx": ("vortex", "8fe341a36ec1b58c81cd0f256fe91bde43282093"),
    "fsim": ("tvm", "51bdaec6e35cddb8256f19a5cd2184b0bb7cb824"),
}


def git(directory, *args):
    return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()


def link(directory, ref, path):
    row = git(directory, "ls-tree", ref, "--", path)
    if not row.startswith("160000 commit ") or row.split("\t", 1)[1] != path:
        raise ValueError(f"Expected submodule at {path} in {ref}")
    return row.split()[2]


def resolve(source):
    if source == "executorch-xnnpack":
        et, commit = resolve("executorch")
        name, revision = "xnnpack", link(et, commit, "backends/xnnpack/third-party/XNNPACK")
    else:
        name, revision = REVISIONS.get(source, (source, None))
    if not name.replace("-", "").isalnum():
        raise ValueError(f"Invalid source {source}")
    path = f"upstream/{name}"
    pinned = link(ROOT, "HEAD", path)
    repo = ROOT / path
    if not (repo / ".git").exists():
        raise ValueError(f"Initialize {path} with python3 source.py init")
    commit = revision or pinned
    if subprocess.run(
        ["git", "cat-file", "-e", commit + "^{commit}"],
        cwd=repo,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode:
        url = git(ROOT, "config", "-f", ".gitmodules", f"submodule.{name}.url")
        subprocess.run(
            ["git", "fetch", "--no-tags", "--depth=1", url, commit], cwd=repo, check=True
        )
    return repo, commit


def export(source, destination, paths):
    repo, commit = resolve(source)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError(f"Export needs an empty directory: {destination}")
    if paths:
        # git archive can prefetch every blob of a partial clone before applying pathspecs.
        # Materialize only the selected files, particularly for generated microkernels.
        listing = git(repo, "ls-tree", "-rz", commit, "--", *paths)
        if not listing:
            raise ValueError(f"No files for {source} under {paths}")
        for entry in listing.rstrip("\0").split("\0"):
            meta, name = entry.split("\t", 1)
            mode, kind, oid = meta.split()
            if kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(f"Expected regular file: {name}")
            out = destination / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("xb") as stream:
                subprocess.run(
                    ["git", "cat-file", "blob", oid], cwd=repo, stdout=stream, check=True
                )
            if mode == "100755":
                out.chmod(0o755)
        return
    with subprocess.Popen(
        ["git", "archive", commit, "--", *paths], cwd=repo, stdout=subprocess.PIPE
    ) as proc:
        subprocess.run(
            ["tar", "-xf", "-", "--no-same-owner", "-C", destination], stdin=proc.stdout, check=True
        )
        if proc.wait():
            raise RuntimeError(f"Cannot export {source} at {commit}")


def initialize():
    version = git(ROOT, "--version").split()[2]
    if tuple(map(int, version.split(".")[:2])) < (2, 36):
        raise SystemExit("Use Git 2.36 or newer for submodule update --filter")
    # Only materialize the selected Exo tile. The catalog reads all tree entries.
    paths = git(ROOT, "ls-tree", "--name-only", "HEAD:upstream").splitlines()
    paths.remove("exo-rvv")
    update = ["git", "submodule", "update", "--init", "--depth=1"]
    subprocess.run(
        [*update, "--jobs=4", "--", *("upstream/" + p for p in paths)], cwd=ROOT, check=True
    )
    with tempfile.TemporaryDirectory() as folder:
        template = Path(folder)
        (template / "config").write_text("[core]\n\tsparseCheckout = true\n")
        (template / "info").mkdir()
        (template / "info/sparse-checkout").write_text(
            "/LICENSE\n/README.md\n/RVV_generator.py\n/kernels/RVV_128_LDX/fp32/4x4/loadAB/macc/\n"
        )
        subprocess.run(
            [*update, "--filter=blob:none", "--", "upstream/exo-rvv"],
            cwd=ROOT,
            env=dict(os.environ, GIT_TEMPLATE_DIR=folder),
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    copy = commands.add_parser("export")
    copy.add_argument("source")
    copy.add_argument("destination", type=Path)
    copy.add_argument("paths", nargs="*")
    args = parser.parse_args()
    if args.command == "init":
        initialize()
    else:
        export(args.source, args.destination, args.paths)
