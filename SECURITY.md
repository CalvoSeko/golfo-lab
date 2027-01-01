# Security Policy

## Threat model and built-in safeguards

Golfo Lab is designed to run ML experiments on ephemeral, potentially untrusted remote GPU instances while keeping local workstations, credentials, and held-out evaluation sets safe:

1. **Credential isolation on remote instances**
   - `golfo_lab.guard` reads `CONTAINER_ID` and `CONTAINER_API_KEY` only inside the watchdog process and disables HTTP redirects (`_NoRedirect`) so bearer tokens cannot leak off-origin.
   - `golfo_lab.remote` generates bootstrap scripts that explicitly `unset HF_TOKEN HUGGING_FACE_HUB_TOKEN CONTAINER_API_KEY` and set `umask 077` before launching training or evaluation code.
2. **Exam and secret firewall when packing**
   - `golfo_lab.pack` refuses symlinks, path traversal, oversized files, and paths matching `forbidden_prefixes` (such as held-out `evals/`).
   - Run `golfo-lab doctor .` before committing to check for accidental personal home paths or leaked token literals.
3. **Untrusted remote artifact ingestion**
   - `golfo_lab.verify` treats downloaded `.tar` / `.tar.gz` archives as untrusted: it enforces an explicit allowlist, rejects symlinks/non-regular entries and path traversal, enforces byte and file-count caps, refuses to overwrite differing existing files, and independently recomputes aggregate scores from per-item rows before committing.
4. **Custom model code (`trust_remote_code`)**
   - Never load third-party or unreviewed model checkpoints with `trust_remote_code=True`. Review all bundled `.py` files and verify SHA-256 digests first.

## Reporting a vulnerability

If you discover a security issue (for example, archive traversal, credential leakage in generated scripts, or guard bypass), please avoid posting exploit details publicly and open a private GitHub Security Advisory on the repository.
