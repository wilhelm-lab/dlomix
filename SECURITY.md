# Security Policy

## Reporting a vulnerability

Please report security issues **privately**, not in a public issue:
use [Report a vulnerability](https://github.com/wilhelm-lab/dlomix/security/advisories/new)
on the repository's Security tab (GitHub private vulnerability reporting).

Include what an attacker controls (a file, a Hub repo, an argument), the affected
function and version, and a minimal reproduction if you have one. We will confirm the
report and work on a fix before the issue is made public. Fixes are announced in the
[CHANGELOG](CHANGELOG.md).

## Supported versions

Security fixes go into the latest release. Upgrade to it to receive them.

| Version | Supported |
| ------- | --------- |
| latest release (0.4.x) | yes |
| older releases | no |

## Loading models and pipelines from others

`InferencePipeline.load`, `InferencePipeline.from_pretrained` and
`FineTunePipeline.from_pretrained` read files that whoever published the bundle wrote.
Load bundles only from sources you trust, and pin a `revision` (a commit hash) for Hub
repos you depend on.

- **PyTorch backend:** since dlomix 0.4.1, a bundle stores the model as
  `model.safetensors` + `model_config.json` and loads without pickle. Bundles from dlomix
  0.4.0 or earlier hold a pickled `model.pt`. Loading one runs code from the file, so it is
  refused unless you pass `allow_pickle=True`. Pass it only for bundles you trust.
- **TensorFlow backend:** `model.keras` is loaded with Keras' `safe_mode`. How safe that
  is depends on your Keras version: older Keras 3 releases have known `safe_mode` bypasses.
  Keep Keras up to date (3.15.0 or later as of December 2026) if you load bundles from
  others.

## Past security fixes

- **Arbitrary code execution when loading a PyTorch inference pipeline** (CWE-502):
  dlomix 0.2.8 to 0.4.0, PyTorch backend. Fixed in 0.4.1; see the CHANGELOG.
