# Security and reproducibility notes

## Maintained environment (23 December 2026)

- Python 3.12.16; PyTorch 2.16.0 CPU wheel; dependency pins in `requirements.txt` and transitive constraints in `constraints-audit.txt`.
- Clean independent environment: installation and dependency consistency check passed; synthetic smoke test passed (VAE loss/backpropagation, restricted checkpoint round-trip, synthetic IID partition).
- The dependency audit queried PyPI using pip-audit against the pinned versions (the CPU build was checked as the public package version 2.16.0). No known vulnerabilities were returned for PyTorch at audit time.
- One outstanding transitive advisory was found: Pillow 13.0.0, [CVE-2026-137940](https://osv.dev/vulnerability/GHSA-rr9w-vmjp-9cg9). No fixed version was reported at the time of the audit. This code has no direct Pillow ImageMath calls; avoid processing untrusted image inputs and monitor upstream releases. No alert has been suppressed.
- Model checkpoint loads now explicitly specify weights_only=True; only load checkpoints from sources you trust.

## Safe use

Research scripts may read serialized experiment artifacts (including Python pickle and, where applicable, SDV model files). Such formats are not safe for arbitrary untrusted inputs: only use files generated locally or supplied through an authenticated, trusted channel. Do not expose this research code as an untrusted file-upload service. Restricted checkpoint loading reduces risk but is not a general guarantee of safety.

## Historical reproducibility

The [pre-security-audit revision](https://github.com/Patricia-A-Apellaniz/fed_vae/tree/3a2322e8b73c6ee1c554821d0eb17941726f4097) preserves the prior source and recorded dependency files. That revision is provided for scientific provenance, not recommended as a security-maintained environment. Earlier versions may contain known vulnerabilities; use an isolated offline environment and trusted inputs if historical reproduction is essential. The current audit does not claim that numerical tables, GPU runs or full research workflows have been independently reproduced. Published data, configurations and results were not overwritten.

For a repeat dependency scan, install pip-audit into a separate tooling environment and run `pip-audit -r constraints-audit.txt --no-deps --disable-pip`. The transitive constraints reflect the tested Linux CPU environment, not every platform or optional dependency.
