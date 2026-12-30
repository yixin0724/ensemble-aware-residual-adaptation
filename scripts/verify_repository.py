"""Verify this repository snapshot and the consistency of its saved results.

Uses only the standard library. This is not a new training or prediction run.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tokenize
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
IGNORED_PARTS = {
    ".git", ".venv", "venv", "__pycache__", ".cache", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "build", "dist", ".idea", ".vscode",
}
IGNORED_ROOTS = {"data", "raw", "runs", "outputs", "tmp"}
WEB_URL = re.compile(r"https?://[^\s<>\"'`]+")
LOCAL_PATH = re.compile(
    r"(?<![^\s\"'`=:(\[{])(?:"
    r"/[A-Za-z_.][\w.+~%@=-]*(?:/[\w.+~%@=-]+)*/?"
    r"|[A-Za-z]:[\\/][^\s<>\"'`]+"
    r"|\\\\[A-Za-z0-9_.-]+\\[^\s<>\"'`]+"
    r"|~[\\/][^\s<>\"'`]+"
    r"|file:/{2}[^\s<>\"'`]+)"
)
# Poppler inserts whitespace around this covariance ratio in supplement Eq. S4.
PDF_COVARIANCE_RATIO = re.compile(r"\bSxy\s*/\s*Sxx\b")
# Poppler can split a normalized scale and its superscript into a path-like
# token.  Limit
# this normalization to PDF-extracted text; source paths retain strict scans.
PDF_MATH_FRAGMENTS = re.compile(r"(?<![\w.])/s(?:2|i)?(?=\s|$)")


def text_paths(text):
    """Find filesystem paths without treating web URLs as drive-letter paths."""
    return [match.group() for match in LOCAL_PATH.finditer(WEB_URL.sub("", text))]


def path_fragment(node, parents):
    """Recognize delimiters and suffixes of paths built from a supplied root."""
    current = node
    while current in parents:
        parent = parents[current]
        if isinstance(parent, ast.IfExp) and current in (parent.body, parent.orelse):
            current = parent
            continue
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add):
            return parent.right is current
        if isinstance(parent, ast.JoinedStr):
            return parent.values[0] is not current
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute):
            return parent.func.attr in {"split", "rsplit", "partition", "rpartition",
                                        "replace", "startswith", "endswith", "lstrip", "rstrip", "strip"}
        break
    return False


def scan_text(name, text):
    """Inspect committed text; return repository-relative finding locations."""
    findings = []

    def inspect(value, line):
        for match in text_paths(value):
            findings.append(dict(path=name, line=line, value=match))

    if Path(name).suffix == ".py":
        tree = ast.parse(text, filename=name)
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and not path_fragment(node, parents):
                inspect(node.value, node.lineno)
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                inspect(token.string, token.start[0])
    else:
        for line, value in enumerate(text.splitlines(), 1):
            # A leading slash in a Git ignore rule anchors it to the repository.
            if Path(name).name == ".gitignore" and value.lstrip("!").startswith("/"):
                continue
            inspect(value, line)
    return findings


def check_portability(files, *, check_pdf=False):
    findings = []
    text_count = pdf_count = 0
    for row in files:
        name = row["path"]
        path = ROOT / name
        if path.suffix == ".pdf":
            if not check_pdf:
                continue
            commands = [
                ("text", "pdftotext", ["-layout", str(path), "-"]),
                ("info", "pdfinfo", [str(path)]),
                ("metadata", "pdfinfo", ["-meta", str(path)]),
                ("links", "pdfinfo", ["-url", str(path)]),
                ("attachments", "pdfdetach", ["-list", str(path)]),
            ]
            for kind, tool, arguments in commands:
                executable = shutil.which(tool)
                require(executable is not None, "PDF inspection requires Poppler tools on PATH: " + tool)
                result = subprocess.run([executable, *arguments], capture_output=True, text=True, timeout=30)
                require(result.returncode == 0, "PDF inspection failed for " + name + " (" + kind + ")")
                if kind == "attachments":
                    require(result.stdout.strip() == "0 embedded files", "Inspect PDF attachments before distribution")
                content = (PDF_COVARIANCE_RATIO.sub("covariance ratio", result.stdout)
                           if kind == "text" else result.stdout)
                if kind == "text":
                    content = PDF_MATH_FRAGMENTS.sub("(math)", content)
                findings.extend(scan_text(name + ":" + kind, content))
            pdf_count += 1
        else:
            findings.extend(scan_text(name, path.read_text()))
            text_count += 1
    require(not findings, "Absolute filesystem path in distributed content: " + json.dumps(findings))
    return dict(text_files_checked=text_count, pdf_files_checked=pdf_count,
                pdf_content_scan="completed" if check_pdf else "not_requested",
                absolute_path_findings=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_text())


def local(name):
    require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid repository path")
    path = ROOT / name
    require(path.resolve().is_relative_to(ROOT) and not path.is_symlink(), "Unsafe repository path")
    return path


def ignored(path):
    rel = path.relative_to(ROOT)
    return (bool(set(rel.parts) & IGNORED_PARTS) or rel.parts[0] in IGNORED_ROOTS
            or any(p.endswith(".egg-info") for p in rel.parts)
            or path.name == ".DS_Store" or path.suffix in {".pyc", ".pyo", ".swp"})


def check_links(files):
    checked = 0
    for row in files:
        path = ROOT / row["path"]
        if path.suffix != ".md":
            continue
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text()):
            target = target.strip().split(" ", 1)[0].strip("<>")
            if target.startswith(("https:", "http:", "mailto:", "#")):
                continue
            target = unquote(target.split("#", 1)[0])
            destination = (path.parent / target).resolve()
            require(destination.is_relative_to(ROOT), f"External local link in {row['path']}")
            require(destination.exists(), f"Broken local link in {row['path']}: {target}")
            checked += 1
    return checked


def main(*, check_pdf=False):
    manifest = read("repository-manifest.json")
    require(manifest["format"] == "ensemble_aware_runoff_repository_v1", "Wrong manifest format")
    declared = set()
    for row in manifest["files"]:
        require(row["path"] not in declared, "Duplicate manifest path")
        path = local(row["path"])
        require(path.is_file() and path.stat().st_size == row["bytes"]
                and digest(path) == row["sha256"], "File identity differs: " + row["path"])
        declared.add(row["path"])
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and not ignored(p)}
    require(actual == declared | {"repository-manifest.json"}, "Undeclared or missing repository files")

    frozen = read("provenance/runtime-sources.json")
    require(len(frozen) == 240, "Missing frozen runtime sources")
    for row in frozen:
        require(digest(local(row["path"])) == row["sha256"], "Changed recorded runtime source")
        expected_runtime = ("code/research/" + row["path"].removeprefix("experiments/drivers/")
                            if row["path"].startswith("experiments/drivers/") else "code/" + row["path"])
        require(expected_runtime == row["runtime_path"], "Changed runtime relocation")
    modified = [row for row in frozen if "transformation" in row]
    require({row["path"] for row in modified} == {
        "src/runoff_response/gefs_streaming.py", "src/runoff_response/dense.py",
        "src/runoff_response/tide_endpoint.py"}, "Unexpected runtime modification set")
    require(all(row.get("source_sha256") and row.get("source_bytes") for row in modified),
            "Missing original identity for a modified runtime source")
    current_sources = {p.relative_to(ROOT).as_posix() for folder in ("src", "experiments/drivers", "experiments/partner_exchange")
                       for p in (ROOT / folder).rglob("*.py")} | {"scripts/rebuild_historical.py"}
    require(current_sources - {r["path"] for r in frozen} == {
        "experiments/drivers/same_pool_weighting_sensitivity_v1.py",
        "experiments/drivers/constrained_fusion_v1.py",
        *["experiments/partner_exchange/" + name for name in (
            "archive.py", "conditional_gain_archive.py", "refit.py", "decode.py",
            "shared.py", "self_control.py", "order_check.py", "cross.py",
            "compare.py", "controls.py", "gate.py", "contrasts.py",
            "exchange_bound.py", "audit_data.py", "tables.py", "check_inputs.py",
        )],
    }, "Unexpected scientific Python source set")
    for path in current_sources:
        ast.parse((ROOT / path).read_text(), filename=path)
    require(len(current_sources) == manifest["python_files"] == 258, "Changed scientific source count")
    reference = read("provenance/reference-sources.json")
    for row in reference["files"]:
        require(digest(local(row["path"])) == row["sha256"], "Changed copied reference input")

    require(manifest.get("project_license_selected") is True and manifest.get("source_license") == "Apache-2.0",
            "Missing project license selection")
    require(digest(ROOT / "LICENSE") == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
            "Changed Apache-2.0 license text")
    require((ROOT / "NOTICE").is_file() and 'license = "Apache-2.0"' in (ROOT / "pyproject.toml").read_text(),
            "Missing attribution notice or package license metadata")
    recipe = read("experiments/recipe/file-manifest.json")
    require(len(recipe["sites"]) == 60 and len(recipe["files"]) == 137, "Changed data recipe")
    for row in recipe["files"]:
        if row["bundled"]:
            require(digest(local("experiments/recipe/layout/" + row["path"])) == row["sha256"], "Changed bundled data metadata")

    science = read("results/reference/scientific-report.json")
    require(len(science["full_period_summaries"]) == 116, "Incomplete saved result summaries")
    require(len({r["model"] for r in science["full_period_summaries"]}) == 58, "Incomplete system set")
    summaries = {(r["model"], r["lead"]): r for r in science["full_period_summaries"]}
    require(len(science["primary_comparisons"]) == 4, "Changed primary comparison set")
    for row in science["primary_comparisons"]:
        main = summaries[row["numerator"], row["lead"]]["macro_nmse"]
        ref = summaries[row["denominator"], row["lead"]]["macro_nmse"]
        require(abs(main - ref - row["macro_nmse_difference"]) < 1e-12, "Saved NMSE difference is inconsistent")
        require(abs(100 * (1 - main/ref) - row["macro_nmse_improvement_percent"]) < 1e-10,
                "Saved relative improvement is inconsistent")
        require(row["bonferroni_interval"][0] < 0 < row["bonferroni_interval"][1], "Primary interval changed")
    historical = (35.91, 15.12)
    for j, lead in enumerate((1, 7)):
        main = summaries["BR_C_full_S", lead]["macro_nmse"]
        ref = summaries["B", lead]["macro_nmse"]
        require(round(100 * (1 - main/ref), 2) == historical[j], "Historical comparison changed")

    lock = read("results/same-pool/protocol-lock.json")
    weights = read("results/same-pool/weights-frozen.json")
    weighted = read("results/same-pool/report.json")
    require(weights["protocol"]["sha256"] == digest(ROOT / "results/same-pool/protocol-lock.json"),
            "Changed weighting protocol identity")
    require(weighted["frozen_weights"]["sha256"] == digest(ROOT / "results/same-pool/weights-frozen.json"),
            "Changed frozen weight identity")
    require(lock["role"] == weighted["role"] == "post_study_development_sensitivity",
            "Changed sensitivity interpretation")
    require(not weighted["new_independent_confirmation"] and not weighted["new_base_training"],
            "Changed sensitivity provenance")
    for choices in weights["choices"].values():
        for choice in choices:
            values = choice["weights"]
            require(len(values) == 3 and min(values) >= 0 and abs(sum(values) - 1) < 1e-12,
                    "Invalid saved convex weights")
            require(choice["independent_active_faces"] == 7, "Missing saved independent solver check")
    require(weighted["original_equal_predictions_exact"], "Equal-pool reconstruction changed")
    require(len(weighted["original_metric_checks"]) == 90
            and all(x["difference"] <= 1e-12 for x in weighted["original_metric_checks"]),
            "Saved metric check changed")
    design = read("results/saved-risk/design-evidence.json")
    for row in design["risk_rows"]:
        require(abs(row["full_risk"] - row["initial_full_risk"] - row["cross_term"]
                    - row["output_change_square"]) < 1e-12, "Saved risk identity changed")
        require(abs(row["anchor_penalty"] - row["output_change_square"]
                    - row["member_change_disagreement"]) < 1e-12, "Saved penalty identity changed")
    replay = read("results/reproduction-summary.json")
    require(replay["status"] == "completed" and replay["scope"] == "full"
            and replay["compared_through_stage"] == 245 and replay["numerical_tolerance"] == 0,
            "Replay summary changed")
    audit = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "audit/reproduce.py")],
                           capture_output=True, text=True, timeout=60)
    require(audit.returncode == 0, "Partner-exchange aggregate audit failed: " + audit.stderr)
    require("D+1" in audit.stdout and "D+7" in audit.stdout,
            "Partner-exchange aggregate audit is incomplete")

    links = check_links(manifest["files"])
    portability = check_portability(manifest["files"] + [{"path": "repository-manifest.json"}],
                                    check_pdf=check_pdf)
    print(json.dumps(dict(status="verified", files=len(declared) + 1,
        frozen_runtime_sources=240, additional_analysis_sources=2,
        partner_analysis_sources=16, aggregate_exchange_audit="passed",
        unchanged_original_runtime_sources=240-len(modified), portability_modified_sources=1,
        license_notice_modified_sources=2,
        reference_systems=58, primary_comparisons=4, checked_local_links=links,
        portability=portability,
        role="Repository identity and saved-evidence consistency",
        training_started=False, predictions_recomputed=False,
        project_license_selected=True, source_license="Apache-2.0", public_release=False), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="Also inspect PDF text, metadata, links, and attachments with Poppler")
    args = parser.parse_args()
    try:
        main(check_pdf=args.pdf)
    except (ValueError, KeyError, OSError, SyntaxError, subprocess.TimeoutExpired) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
