# Autoresearch and Experimentation Harness

`golfo_lab` is a lightweight, zero-dependency core Python library and CLI for running **disciplined, preregistered ML experimentation campaigns** — whether driven by humans or autonomous research agents on ephemeral cloud GPUs.

Every guardrail in `golfo_lab` was distilled from real failure modes observed during multi-round GPU campaigns: reused development panels, silent exam leakage, runaway rented instances, tampered or truncated remote tarballs, and post-hoc threshold tuning.

## Lifecycle

```mermaid
flowchart LR
  A["1. Lock panels<br/>golfo-lab lock"] --> B["2. Proof gate (optional)<br/>golfo-lab certify"]
  B --> C["3. Bundle + bootstrap<br/>golfo-lab pack / bootstrap"]
  C --> D["4. Guarded GPU run<br/>golfo-lab guard + run.sh"]
  D --> E["5. Allowlist verify<br/>golfo-lab verify"]
  E --> F["6. Paired gate<br/>golfo-lab stats"]
  F --> G["7. Append ledger<br/>golfo-lab ledger"]
  G -->|carry excluded digests forward| A
```

## Core modules and guarantees

### 1. Leak-free panel locking (`golfo_lab.lock`)

Adaptive research campaigns overfit quickly if successive rounds re-evaluate on the same development samples. `lock` enforces:

- **Monotonic cumulative exclusion**: Every round loads prior `excluded.json` and `expected.json` digests (plus optional training-prefix digests) and asserts zero overlap with newly selected items.
- **Model-independent systematic sampling**: Within each stratum (e.g., `(lang, source)`), items are ordered deterministically and selected at evenly spaced midpoints `(2*j + 1) * n // (2 * quota)` — never by model loss or platform-dependent RNGs.
- **Metadata-only immutable sealing**: Writes `expected.json`, `excluded.json`, and `lock.json` via `persist_immutable`, refusing silent mutation once sealed. Raw copyrighted or private corpus text stays out of lock manifests.

```bash
golfo-lab lock \
  --pool a=candidates_a.jsonl --pool b=candidates_b.jsonl \
  --strata lang source --quota 32 \
  --exclude prev/excluded.json --exclude prev/expected.json \
  --out runs/round-02/lock
golfo-lab lock-verify runs/round-02/lock/expected.json runs/round-02/lock/excluded.json --strata lang source
```

### 2. AST-closure exam-firewalled bundling (`golfo_lab.pack`)

Uploading an entire repository to a remote GPU risks leaking held-out test sets, local credentials, or stale files. `pack` enforces:

- **Static AST dependency closure**: Walks `ast.parse` (including function-local and conditional imports) from declarative entry modules without importing PyTorch or executing code.
- **Exam firewall**: Blocks any archive member matching `forbidden_prefixes` (default: `("evals/",)`), rejects symlinks, rejects path traversal (`..`), enforces per-file size caps, and checks Python syntax before packing.
- **Pinned hashes and determinism**: Verifies SHA-256 of pinned assets (tokenizers, frozen configs, calibration artifacts), normalizes text line endings to LF, sets `mtime=0`, and embeds `inputs.sha256`.

```bash
golfo-lab pack --config examples/minigolfo/bundle_example.json --out runs/round-02/bundle
golfo-lab pack-verify runs/round-02/bundle/input.tar.gz --forbid evals/
```

### 3. Time and transfer self-destruct guard (`golfo_lab.guard`) & bootstrap (`golfo_lab.remote`)

Autonomous GPU runs can stall, loop, or flood paid egress bandwidth. `guard` and `remote` separate privileges and enforce hard caps:

- **Pure stdlib**: `golfo_lab/guard.py` has zero third-party dependencies so it runs on bare cloud containers.
- **Dual caps**: Monitors both wall-clock UTC deadline (backed by `time.monotonic()` against clock skew) and cumulative non-loopback network transfer via `/proc/net/dev`.
- **Fail-fast preflight**: Verifies self-management API access (`GET`) before arming, and uses a `NoRedirect` HTTP handler so bearer tokens never leak on redirects.
- **Heartbeat coupling**: Writes atomic `guard.status` (`updated_epoch deadline_epoch transfer_bytes`). The generated `run.sh` (`golfo-lab bootstrap`) calls `guard_ok` before setup, before execution, and after execution, computes `timeout --kill-after=20` dynamically from the remaining deadline minus a safety reserve, acquires an exclusive `flock`, and `unset`s `CONTAINER_API_KEY` / `HF_TOKEN` before launching the workload.

```bash
# On the remote instance (run in background before run.sh):
python -m golfo_lab guard "$CONTAINER_ID" +40m --max-bytes 10GB --status-file guard.status

# Generate the paired hardened runner script locally:
golfo-lab bootstrap \
  --command "python -B -u -m mypkg.train" \
  --out-dir resultados/round-02 \
  --guard-max-bytes 9500000000 \
  --output runs/round-02/run.sh
```

For local tests or CI without cloud credentials, pass `--provider dry-run`.

### 4. Untrusted artifact verification (`golfo_lab.verify`)

Remote GPU outputs are treated as untrusted inputs:

- **Allowlist-only extraction**: Rejects symlinks, hardlinks, path traversal, duplicate entries, oversized archives/members, and any file not explicitly allowlisted by exact name or full-match regex.
- **Transactional, non-destructive writes**: Verifies every member and checks destination conflicts before writing a single byte. Existing files with differing content are never overwritten unless explicitly marked `append_only_files` and strictly extending the prior prefix.
- **Independent score & probe recomputation**: Cross-checks per-document rows against sealed `expected.json` and `excluded.json`, verifies causality/normalization/batch-invariance bounds, and recomputes weighted metrics directly from raw rows to catch aggregation bugs or tampered summaries.

### 5. Paired stratified bootstrap & promotion gates (`golfo_lab.stats`)

To avoid chasing noise or cherry-picking slices after seeing results:

- **Paired stratified resampling**: Draws the exact same document indices across all arms within every `(group, *strata_keys)` cell, supporting both pairwise differences and multi-arm linear/interaction contrasts.
- **Optional NumPy acceleration**: Vectorized with NumPy when installed, with an exact pure-stdlib fallback when NumPy is absent.
- **Declarative preregistered gates**: Freeze a JSON `PromotionRule` before running — specifying minimum effect floors against base and negative/placebo controls, 95% CI excluding zero, improvement across every required pool/slice, minimum primary groups improved, and no-regression slices — and render an auditable Markdown report.

### 6. Append-only experiment ledger (`golfo_lab.ledger`)

Maintains a structured `ledger.jsonl` across rounds and enforces:

- Unique `run_id` values and valid SHA-256 digests (`bundle_sha256`, `result_sha256`).
- Monotonic cumulative panel exclusion counts (cannot silently claim fewer excluded items than prior rounds consumed).
- Deterministic Markdown rendering (`golfo-lab ledger render`).

### 7. Lean 4 proof gates (`golfo_lab.certify`)

When an experiment includes formal guarantees (such as the Fixed Share regret bound in `experimentos/copia/Buscar.lean`), `certify` compiles Lean modules in an isolated temporary directory, rejects `sorry`, checks `#print axioms` against Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`), verifies source SHA-256 immutability during execution, and parses admitted candidate lists.

### 8. Open-source privacy & secret check (`golfo-lab doctor`)

Before committing or opening a PR, run:

```bash
golfo-lab doctor .
```

It scans tracked/source text files (ignoring `.git`, `.venv`, `resultados/`, `datos/`) for accidental personal home paths (`C:\Users\...`, `/mnt/c/Users/...`, `/Users/...`) and leaked API tokens (`hf_...`, `ghp_...`, `CONTAINER_API_KEY=...`).

## Adapting to another benchmark

`golfo_lab` makes no assumptions about language modeling, PyTorch, or Parámetro Golfo:

- For **classification or QA accuracy**, set `"denominator_key": null` and `"scale": 1.0`, `"lower_is_better": false` in your promotion rule JSON, and emit per-item `0/1` or continuous scores.
- For **custom cloud providers**, implement the two-method `InstanceProvider` protocol (`verify(instance_id)` and `destroy(instance_id)`) and pass it to `run_guard()`.
- For **any Python codebase**, point `pack`'s JSON config at your `package_prefix` and `entry_modules` with your own `forbidden_prefixes` (e.g., `["test_data/", "secrets/"]`).
