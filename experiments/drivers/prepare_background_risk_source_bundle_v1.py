"""Preserve the active source identity in a small, internal review bundle.

This is source preparation, not a public release or numerical reproduction.
The running study and its frozen configuration are read-only.
"""
from collections import Counter, deque
from datetime import datetime, timezone
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


CODE = Path(__file__).resolve().parents[1]
W = CODE.parent
E = W / "background-risk-confirmation-2026-11-12"
PLAN = E / "locks/early-selection-execution-v1.json"
OUT = E / "results/source-preparation-v1"
ROOT = OUT / "review-bundle"
ENTRYPOINTS = (
    "execute_background_risk_early_selection_v1",
    "execute_background_risk_confirmation_v1",
    "configure_background_risk_confirmation_v4",
    "review_background_risk_remaining_cost_v1",
    "prepare_background_risk_selected_execution_v1",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(path, root=W):
    data = path.read_bytes()
    return dict(path=str(path.relative_to(root)), bytes=len(data), sha256=sha(data))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def import_closure():
    modules = {}
    for path in (CODE / "src").rglob("*.py"):
        parts = list(path.relative_to(CODE / "src").with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join(parts)] = path
    for path in (CODE / "research").glob("*.py"):
        modules[path.stem] = path
    for path in (CODE / "scripts").glob("*.py"):
        modules.setdefault(path.stem, path)
    pending, seen, edges, dynamic = deque(ENTRYPOINTS), set(), [], []
    while pending:
        name = pending.popleft()
        if name in seen:
            continue
        seen.add(name)
        path = modules[name]
        source = path.read_text()
        prefix = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
        for node in ast.walk(ast.parse(source, filename=str(path))):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = (".".join(prefix[:len(prefix) - node.level + 1] +
                    (node.module.split(".") if node.module else [])) if node.level else (node.module or ""))
                targets = [base] + [(base + "." + alias.name).strip(".") for alias in node.names]
            elif isinstance(node, ast.Call):
                function = node.func
                if ((isinstance(function, ast.Attribute) and function.attr in ("import_module", "spec_from_file_location"))
                        or (isinstance(function, ast.Name) and function.id == "__import__")):
                    dynamic.append(dict(module=name, line=node.lineno, expression=ast.get_source_segment(source, node)))
            for target in targets:
                if target in modules:
                    edges.append(dict(importer=name, dependency=target, line=node.lineno))
                    pending.append(target)
    return modules, seen, edges, dynamic


def main():
    started = time.monotonic()
    if OUT.exists():
        raise FileExistsError("Keep the source preparation and its actual review; use a new version")
    if shutil.disk_usage(W).free < 20 * 2**30:
        raise RuntimeError("Insufficient disk headroom for source preparation")
    plan = json.loads(PLAN.read_text())
    if plan.get("format") != "background_risk_early_selection_execution_v1" or len(plan["sources"]) != 303:
        raise ValueError("This bounded export targets the documented early-selection plan")
    frozen = {item["path"]: item for item in plan["sources"]}
    selected = dict(frozen)
    modules, reached, edges, dynamic = import_closure()
    if dynamic:
        raise ValueError("Inspect dynamic loading before claiming a complete source closure")
    extras = [modules[name] for name in sorted(reached)] + [
        PLAN, W / "scripts/guarded_exec.py", Path(__file__),
        CODE / "pyproject.toml", CODE / "requirements-tested.txt", CODE / "README.md",
        CODE / "docs/background-risk-confirmation.md", CODE / "docs/retained-fusion-reproduction.md",
        CODE / "docs/sources.md",
    ]
    for path in extras:
        selected.setdefault(str(path.relative_to(W)), record(path))
    total_bytes = sum(item["bytes"] for item in selected.values())
    if total_bytes > 64 * 2**20:
        raise RuntimeError("Stop before exporting an unexpectedly large review bundle")
    payloads = {}
    for name, item in selected.items():
        source = (W / name).resolve()
        if not source.is_relative_to(W) or source.suffix not in (".py", ".json", ".md", ".toml", ".txt"):
            raise ValueError(f"Unexpected review-bundle source: {source}")
        data = source.read_bytes()
        if len(data) != item["bytes"] or sha(data) != item["sha256"]:
            raise ValueError(f"Source identity changed before export: {name}")
        payloads[name] = data
    OUT.mkdir(parents=True)
    entries = []
    for name in sorted(selected):
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payloads[name])
        item = selected[name]
        if record(target, ROOT) != item:
            raise ValueError(f"Copy identity differs: {name}")
        entries.append(dict(item, bound_to_active_plan=name in frozen))
    unbound_dependencies = [str(modules[name].relative_to(W)) for name in sorted(reached)
        if str(modules[name].relative_to(W)) not in frozen]
    manifest = dict(format="background_risk_source_review_bundle_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="internal_source_review_before_final_paper_release", plan=record(PLAN), files=entries,
        active_plan_source_count=len(frozen), source_bytes=total_bytes,
        static_entrypoints=list(ENTRYPOINTS), static_local_module_count=len(reached), import_edges=edges,
        additional_dependencies_not_in_early_plan=unbound_dependencies,
        copied_without_source_changes=True, public_release=False, raw_arrays_included=False,
        model_checkpoints_included=False, full_reproduction_claimed=False,
        note="Frozen metadata retain original identities, machine paths and references to unbundled inputs. Do not execute the scientific plan from this review bundle.")
    write_json(ROOT / "source-manifest.json", manifest)
    (ROOT / "README.md").write_text(
        "# 当前背景风险方法的代码复核包\n\n"
        "这是供内部审阅的固定源码副本。它保留正式早期计划绑定的全部源码与轻量元信息，并补齐当前、后续入口的静态导入依赖。"
        "没有重新训练模型，没有流量或天气数组、模型权重或新确认结果，也没有公开发布。\n\n"
        "`source-manifest.json` 记录每个文件的来源路径、大小和 SHA-256。`runoff-response-code/` 集中模型、输入与训练模块、科学程序和依赖说明。"
        "当前绑定的 211 个公共 Python 文件保持原样；其中部分是共享工厂导入或历史分支，不能在运行期间删改。\n\n"
        "原计划、来源与成本记录用于追溯，仍包含原工作区路径、原始时钟和未打包输入的引用，不能当作其他机器已经准入的新作业。"
        "整轮异地复现仍需最终方法对应的数据取得与重建说明、新位置的清单、新输出目录及真实资源配置；新 60 站的全部结果尚未完成。\n\n"
        "本轮只检查复制字节、Python 语法、模块导入路径和三个命令的帮助入口。没有验证异地原始输入至完整结果的运行。"
        "依赖与来源见代码目录中的 `requirements-tested.txt` 和 `docs/sources.md`；这些来源文档的早期进度陈述保留原时点。"
        "最终许可证、作者、论文引用和第三方材料使用范围随实际发布版补齐，不根据这份内部复核包推定已经满足公开分发条件。\n"
    )
    for entry in entries:
        if entry["path"].endswith(".py"):
            ast.parse((ROOT / entry["path"]).read_text(), filename=entry["path"])
    check_script = OUT / "inspect_imports.py"
    check_script.write_text(
        "from pathlib import Path\nimport importlib,json,sys\n"
        "root=Path(sys.argv[1]).resolve()\n"
        "sys.path[:0]=[str(root/'runoff-response-code/src'),str(root/'runoff-response-code/research')]\n"
        "entries=json.loads(sys.argv[2])\n"
        "for name in entries: importlib.import_module(name)\n"
        "loaded=[]\n"
        "for name,module in sorted(sys.modules.items()):\n"
        " path=getattr(module,'__file__',None)\n"
        " if path and (name=='runoff_response' or name.startswith('runoff_response.') or name in entries):\n"
        "  path=Path(path).resolve()\n"
        "  if not path.is_relative_to(root): raise RuntimeError('Project module escaped snapshot: '+name+' '+str(path))\n"
        "  loaded.append({'name':name,'path':str(path.relative_to(root))})\n"
        "print(json.dumps({'status':'passed','modules':loaded}))\n"
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=str(W / "tmp"))
    commands = [[sys.executable, "-B", str(check_script), str(ROOT), json.dumps(sorted(reached))]]
    for name in ("execute_background_risk_early_selection_v1", "configure_background_risk_confirmation_v4",
                 "run_background_risk_base_study_v1"):
        commands.append([sys.executable, "-B", str(ROOT / "runoff-response-code/research" / (name + ".py")), "--help"])
    checks = []
    for index, command in enumerate(commands, 1):
        before = time.monotonic()
        run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
        stdout, stderr = OUT / f"check-{index:02d}.stdout.txt", OUT / f"check-{index:02d}.stderr.txt"
        stdout.write_text(run.stdout)
        stderr.write_text(run.stderr)
        result = dict(command=command, returncode=run.returncode, seconds=time.monotonic()-before,
            stdout=record(stdout), stderr=record(stderr))
        checks.append(result)
        write_json(OUT / f"check-{index:02d}.json", result)
        if run.returncode != 0:
            raise RuntimeError(f"Source-bundle interface check {index} failed; preserve its output")
    for name, data in payloads.items():
        if (ROOT / name).read_bytes() != data or (W / name).read_bytes() != data:
            raise ValueError(f"Source changed during source preparation: {name}")
    extras_after = [p for p in ROOT.rglob("*") if p.is_file() and str(p.relative_to(ROOT)) not in
        {*selected, "source-manifest.json", "README.md"}]
    if extras_after:
        raise ValueError(f"Unexpected writes in import-only inspection: {extras_after}")
    archive = OUT / "background-risk-source-review.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as stream:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file():
                stream.write(path, arcname=str(path.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError("Review archive has a CRC error")
        for item in entries:
            if sha(stream.read(item["path"])) != item["sha256"]:
                raise ValueError(f"Archived identity differs: {item['path']}")
    final = dict(status="completed", created_utc=datetime.now(timezone.utc).isoformat(),
        seconds=time.monotonic()-started, archive=record(archive), manifest=record(ROOT / "source-manifest.json"),
        active_plan_sources=len(frozen), files_with_source_identities=len(entries), source_bytes=total_bytes,
        source_extensions=dict(Counter(Path(x["path"]).suffix for x in entries)),
        static_local_modules=len(reached), additional_dependencies=unbound_dependencies, checks=checks,
        all_copied_and_archived_source_hashes_match=True, source_files_changed=False,
        active_experiment_not_restarted=True, raw_or_prepared_arrays_read=False,
        new_model_fitting=False, new_confirmation_results=False, public_release=False,
        portability_scope="source syntax, imports and help interfaces only; original plan not runnable in this bundle",
        required_next_steps=["complete the new scientific confirmation and review",
            "form the final-result-specific acquisition and reconstruction recipe",
            "create location-specific manifests and new resource admission for a fresh run",
            "complete source-attribution and release-license decisions for the final distributed files"])
    write_json(OUT / "report.json", final)
    print(json.dumps({k: final[k] for k in ("status", "seconds", "active_plan_sources", "files_with_source_identities",
        "source_bytes", "static_local_modules", "additional_dependencies", "archive", "public_release")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
