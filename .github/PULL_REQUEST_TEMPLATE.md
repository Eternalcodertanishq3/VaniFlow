## Summary

<!-- What changed and why? Keep it concise and factual. -->

## Type of change

- [ ] Bug fix
- [ ] Feature
- [ ] Documentation / templates
- [ ] Benchmark report (`vaaniflow-bench`)
- [ ] Security / CI / packaging

## Verification checklist

- [ ] `ruff check vaaniflow/ api/ tests/` and `ruff format --check vaaniflow/ api/ tests/` pass
- [ ] `mypy --check-untyped-defs --ignore-missing-imports vaaniflow/ api/` passes
- [ ] Fast offline test suite passes (`pytest tests/unit tests/integration -m "not slow_models"`)
- [ ] No secrets, `.env` values, or raw audio/video files under `benchmarks/data/` committed
- [ ] Benchmark numbers (if any) are real measured runs with honest caveats and reproduction commands
- [ ] `frontend/dist/` rebuilt if `frontend/src/` changed
