"""Vendored from https://github.com/guandeh17/Self-Forcing (Apache-2.0, see LICENSE, commit in UPSTREAM_COMMIT):
wan/modules/{attention,model,causal_model}.py. Changes: package-relative imports; flash_attention() falls back to
SDPA when flash-attn is not installed (exact for the unmasked calls of the T2V model; masked calls are refused)."""
