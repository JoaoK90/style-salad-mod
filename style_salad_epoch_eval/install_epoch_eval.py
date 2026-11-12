#!/usr/bin/env python3
"""Add generated-motion SRA/FID monitoring to the existing validation trainer."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path
import textwrap

MARKER = "STYLE_SALAD_EPOCH_EVAL_V1"


def patch_trainer(source):
    if MARKER in source:
        return source
    tree = ast.parse(source)
    mains = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    if len(mains) != 1:
        raise ValueError("Expected one main() function in train.py.")
    main = mains[0]
    loops = [node for node in main.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == "epoch"]
    if len(loops) != 1:
        raise ValueError("Expected one epoch loop directly inside main().")
    loop = loops[0]
    names = {node.id for node in ast.walk(main) if isinstance(node, ast.Name)}
    if not {"config", "validation_state", "model", "device", "writer"} <= names:
        raise ValueError("Install the held-out validation package first (validation_state is required).")
    validation_calls = [node for node in ast.walk(loop) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name) and node.func.id == "run_validation_epoch"]
    if len(validation_calls) != 1:
        raise ValueError("Expected one run_validation_epoch() inside the epoch loop.")
    position = main.body.index(loop)
    if position + 1 >= len(main.body):
        raise ValueError("Could not locate the writer.close() block after training.")
    close = main.body[position + 1]
    if not (isinstance(close, ast.If) and len(close.body) == 1
            and isinstance(close.body[0], ast.Expr)
            and isinstance(close.body[0].value, ast.Call)
            and ast.unparse(close.body[0].value) == "writer.close()"
            and not close.orelse):
        raise ValueError("Unrecognized writer.close() block; no files were changed.")
    lines = source.splitlines(keepends=True)
    original_loop = "".join(lines[loop.lineno - 1:loop.end_lineno])
    body_indent = " " * (loop.col_offset + 4)
    original_loop += "\n" + body_indent + "if epoch_evaluator is not None:\n"
    original_loop += body_indent + "    epoch_evaluator.run_epoch(model, epoch, writer)\n"
    indent = " " * loop.col_offset
    replacement = (
        indent + "epoch_evaluator = prepare_epoch_evaluator(config, validation_state, model, device)\n"
        + indent + "try:\n" + textwrap.indent(original_loop, "    ")
        + indent + "finally:\n"
        + indent + "    try:\n"
        + indent + "        if epoch_evaluator is not None:\n"
        + indent + "            epoch_evaluator.save_curves(writer)\n"
        + indent + "    finally:\n"
        + textwrap.indent("".join(lines[close.lineno - 1:close.end_lineno]), "        ")
    )
    lines[loop.lineno - 1:close.end_lineno] = replacement.splitlines(keepends=True)
    # Insert below module docstrings and future imports when present.
    insert = 0
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)) or (
                isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            insert = node.end_lineno
        else:
            break
    lines[insert:insert] = [f"# {MARKER}\n",
                           "from style_salad.training.epoch_eval import prepare_epoch_evaluator\n"]
    result = "".join(lines)
    compile(result, "train.py", "exec")
    return result


def install(project, config_path, dry_run=False):
    import yaml

    project = Path(project).resolve()
    config_path = project / config_path
    trainer = project / "src/style_salad/training/train.py"
    runtime = trainer.with_name("epoch_eval.py")
    source = trainer.read_text()
    patched = patch_trainer(source)
    config = yaml.safe_load(config_path.read_text())
    if not config.get("validation", {}).get("enabled", False):
        raise ValueError("The input config must enable held-out validation.")
    if config.get("dataset", {}).get("class") != "Dataset100STYLE":
        raise ValueError("This integration requires Dataset100STYLE.")
    output_config = config_path.with_name(config_path.stem + "_eval" + config_path.suffix)
    config["epoch_eval"] = {
        "enabled": True, "seed": int(config.get("random_seed", 42)),
        "max_samples": 256, "batch_size": 8, "num_inference_steps": 50,
    }
    # The existing load_config() namespaces outputs/checkpoints by YAML path.
    config["run_name"] = output_config.stem
    config_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    if output_config.exists():
        previous = yaml.safe_load(output_config.read_text())
        if not previous.get("epoch_eval", {}).get("enabled", False):
            raise ValueError("Refusing to replace an unrelated config: " + str(output_config))
        config_text = output_config.read_text()
    runtime_text = Path(__file__).with_name("epoch_eval.py").read_text()
    compile(runtime_text, str(runtime), "exec")
    print("Trainer:", trainer)
    print("New config:", output_config)
    print("Every epoch: Eval/SRA (%), Eval/FID; final PNGs: epoch_eval/SRA.png, FID.png")
    if dry_run:
        print("Dry run passed. No files were changed.")
        return
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    originals, written = {}, []
    try:
        for path, content in ((runtime, runtime_text), (output_config, config_text), (trainer, patched)):
            originals[path] = path.read_bytes() if path.exists() else None
            if originals[path] == content.encode():
                continue
            if originals[path] is not None:
                backup = path.with_name(path.name + ".pre_epoch_eval_" + timestamp + ".bak")
                backup.write_bytes(originals[path])
                print("Backup:", backup)
            temp = path.with_name(path.name + ".epoch_eval_tmp")
            temp.write_text(content)
            temp.replace(path)
            written.append(path)
    except Exception:
        for path in reversed(written):
            if originals[path] is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(originals[path])
        raise
    print("Installed. Start a new training using", output_config.relative_to(project))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=".")
    parser.add_argument("--config", default="configs/hti_train_val.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        install(args.project, args.config, args.dry_run)
    except (ValueError, FileNotFoundError, SyntaxError) as error:
        parser.exit(1, f"Installation stopped: {error}\n")


if __name__ == "__main__":
    main()
