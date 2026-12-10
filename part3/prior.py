"""
Our projects 1 and 2, used from their own repository instead of copied into this one.

Project 1 (part1.nli) and project 2 (part2.nli, part2.run_cv, part2.probes) live in the project 2 repository
(github.com/Felix-Bergmann-Code/nlp_project2), which also holds project 1's code in its part1 folder and the trained
models on disk. This repository has the course's own (empty) part1/part2 templates under the same package names, so
we put the project 2 repository first on sys.path and make sure `import part1` / `import part2` resolve there.

Where the repository is found, first match wins:
    $NLP_PRIOR_REPO                                       (set this if yours lives elsewhere)
    <this repo>/../../project 2/nlp_project2               (our Macs: the course folder layout)
    ~/nlp_project2                                         (Snellius)
"""
import importlib
import os
import sys
from pathlib import Path

PART3_DIR = Path(__file__).resolve().parent
REPO_DIR = PART3_DIR.parent

_CANDIDATES = [
    os.environ.get("NLP_PRIOR_REPO"),
    REPO_DIR.parent / "project 2" / "nlp_project2",
    Path.home() / "nlp_project2",
]


def prior_repo():
    for candidate in _CANDIDATES:
        if candidate and (Path(candidate) / "part2" / "nli.py").exists():
            return Path(candidate).resolve()
    raise FileNotFoundError(
        "Could not find our project 2 repository (with part1/ and part2/). Clone "
        "https://github.com/Felix-Bergmann-Code/nlp_project2 and set NLP_PRIOR_REPO to its folder."
    )


def _activate():
    root = str(prior_repo())
    if sys.path[0] != root:
        if root in sys.path:
            sys.path.remove(root)
        sys.path.insert(0, root)
    # if the course templates of this repository were imported first, forget them
    for name in [m for m in sys.modules if m.split(".")[0] in ("part1", "part2")]:
        module_file = getattr(sys.modules[name], "__file__", None) or ""
        if not module_file.startswith(root):
            del sys.modules[name]
    return root


def load(module):
    """import a module of projects 1/2, e.g. load("part2.nli")"""
    root = _activate()
    mod = importlib.import_module(module)
    assert str(mod.__file__).startswith(root), f"{module} was imported from {mod.__file__}, not from {root}"
    return mod


# ---------------------------------------------------------------------------------------------------------------------
# Results of projects 1 and 2 that part 3 compares against
# ---------------------------------------------------------------------------------------------------------------------

# the three systems with a final model: project 1's best, project 2's embed-and-pool and project 2's best (BiLSTM)
PRIOR_SYSTEMS = {
    "p1/mlp overlap": "P1 MLP (overlap features)",
    "pool/pair": "P2 embed-and-pool",
    "lstm/pair": "P2 BiLSTM",
}
ALL_PREMISES = 128_107


def results_dir(kind="cv"):
    return prior_repo() / "part2" / "results" / kind / f"premises-{ALL_PREMISES}"


def system_dir(name, kind="cv"):
    return results_dir(kind) / name.replace("/", "__").replace(" ", "_")
