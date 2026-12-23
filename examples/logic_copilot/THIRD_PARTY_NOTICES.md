# Third-Party Notices — onb-logic-copilot

- **ONB (Open Neural Bus)** — Apache-2.0. Host runtime, ABI v1 schemas,
  Constrained JSON backend, trace and permission-manifest primitives.
- **Z3 Theorem Prover (`z3-solver`)** — MIT License. Microsoft Research.
  Used strictly as a deterministic local QF_LIA solver behind the SQLite policy
  envelope (timeout 500 ms; domain <= 12; categories <= 10; clauses <= 128;
  quantifier-free linear integer arithmetic only).
- **XGrammar** — Apache-2.0. Optional constrained JSON decoding provider used
  by `onb.backends.ConstrainedJSONBackend` to constrain the AST output of the
  frozen host model.
- **Qwen2.5-1.5B-Instruct** — Apache-2.0. Frozen host model family.
