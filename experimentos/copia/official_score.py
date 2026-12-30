"""Evaluate one trusted local HF export with the competition's own tasks and scorer."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .weights import PESOS


TASK = "spanislm_bpb_heldout"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inputs(repo, model, batch, device, smoke):
    exam = repo / "evals/bpb_heldout"
    manifest = _read(exam / "data/manifest.json")
    tokenizer = repo / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    if _sha(model / "tokenizer.json") != _sha(tokenizer) or _read(model / "config.json")["eos_token_id"] != 1:
        raise ValueError("Expected the official tokenizer and EOS token 1")
    files = [p for p in model.iterdir() if p.suffix in {".json", ".py", ".safetensors", ".bin"} and p.is_file()]
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError("Missing local model weights")
    tasks = exam / "tasks"
    assets = [exam / "tools/bpb_ponderado.py", exam / "data/manifest.json", tasks / "bpb_data.py",
              tasks / f"{TASK}.yaml", *(tasks / f"spanislm_bpb_{lang}.yaml" for lang in PESOS)]
    for lang in PESOS:
        if _sha(exam / f"data/bpb_{lang}.jsonl") != manifest["languages"][lang]["file_sha256"]:
            raise ValueError(f"Exam digest mismatch for {lang}")
    return dict(model={p.name: _sha(p) for p in files}, exam={p.name: _sha(p) for p in assets},
                batch=batch, device=device, smoke=smoke, lm_eval=version("lm_eval"),
                transformers=version("transformers"), torch=version("torch"))


def _scores(result, official):
    # Keep full precision from lm-eval once the official scorer has accepted the run.
    by_language = {k: result["results"][f"spanislm_bpb_{k}"]["bits_per_byte,none"] for k in PESOS}
    if not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in by_language.values()):
        raise ValueError("Invalid bits per byte")
    weighted = sum(PESOS[k] * v for k, v in by_language.items())
    if f"ponderado: {weighted:.4f}" not in official.splitlines():
        raise ValueError("Official weighted BPB disagrees with the raw results")
    return dict(weighted_bpb=weighted, by_language=by_language, official=official)


def run(repo, model, out, device="cuda", batch=4, smoke=False):
    """Keep every attempt. Only the marker for a fully checked run can be reused."""
    repo, model, out = (Path(p).resolve() for p in (repo, model, out))
    if batch < 1:
        raise ValueError("Batch size must be positive")
    if out == model:
        raise ValueError("Use a separate evaluation directory")
    exam = repo / "evals/bpb_heldout"
    marker = out / ("smoke.json" if smoke else "summary.json")
    if (out / ("summary.json" if smoke else "smoke.json")).exists():
        raise ValueError("Use different output directories for smoke and full evaluations")
    inputs = _inputs(repo, model, batch, device, smoke)
    if marker.exists():
        saved = _read(marker)
        if saved["inputs"] != inputs or _sha(out / saved["result"]) != saved["sha256"]:
            raise ValueError("Evaluation inputs or results changed. Use a new output directory.")
        return saved

    out.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=out, prefix="attempt-"))
    print(f"Evaluating in {attempt}", flush=True)
    args = dict(pretrained=str(model), prefix_token_id=1, trust_remote_code=True)
    command = [sys.executable, "-m", "lm_eval", "run", "--model", "hf", "--model_args", json.dumps(args),
               "--tasks", TASK, "--include_path", str(exam / "tasks"), "--device", device,
               "--batch_size", str(batch), "--output_path", str(attempt)]
    if smoke:
        command.extend(["--limit", "2"])
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    subprocess.run(command, cwd=repo, env=env, check=True)
    found = list(attempt.rglob("results_*.json"))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one lm-eval result in {attempt}")
    path = found[0]
    raw = _read(path)
    if raw["config"].get("limit") != (2 if smoke else None):
        raise ValueError("Unexpected lm-eval limit")
    summary = dict(inputs=inputs, smoke=smoke, result=path.relative_to(out).as_posix(), sha256=_sha(path))
    if smoke:
        if any(raw["n-samples"][f"spanislm_bpb_{k}"]["effective"] != 2 for k in PESOS):
            raise ValueError("Expected two smoke examples per language")
    else:
        official = subprocess.run([sys.executable, str(exam / "tools/bpb_ponderado.py"), str(path)],
                                  cwd=repo, env=env, check=True, stdout=subprocess.PIPE, encoding="utf-8")
        summary.update(_scores(raw, official.stdout.strip()))
    if _inputs(repo, model, batch, device, smoke) != inputs:
        raise ValueError("Evaluation inputs changed during this attempt")
    pending = attempt / "pending.json"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(marker)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run two examples per language without scoring")
    summary = run(**vars(parser.parse_args(argv)))
    print("Smoke check passed" if summary["smoke"] else summary["official"])


if __name__ == "__main__":
    main()
