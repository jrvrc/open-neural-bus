# AGENTS.md — Teacher-Compiled Parametric CAD Copilot on Open Neural Bus (`v0.3.0`)

## 1. Role & Core Thesis
You are the **Teacher / Compiler Agent**. Your job is to compile a reliable, zero-drift, offline **Parametric CAD Copilot** for a small Student LLM (`Qwen2.5-0.5B` / `Qwen2.5-1.5B`) on top of `jrvrc/open-neural-bus` (`v0.3.0` on `main`).

Instead of letting a small `1.5B` model hallucinate raw CAD scripts or engineering tolerances:
1. **You (the Teacher)** author and pre-verify a parametric CAD library in **SQLite**, a headless **`build123d`** geometry validator, a **Deterministic Controller**, and **span-annotated training datasets**.
2. **The Student (`0.5B` / `1.5B`)** compiles compact `.nmod` sensors and single-active behavioral writers locally.
3. **At Runtime:** A single prefill pass detects bounded CAD intent + safety risks (`0` schema tokens, `0` decode steps before validation), SQLite + Python execute exact parametric CAD math and validate the solid, and the Student phrases verified engineering checks and summaries with **`0.0000%` idle drift** on unrelated chat.

---

## 2. Hard Architectural Invariants (From `v0.3.0` Empirical Boundaries)
Never violate these proven limits of the `ONB-0.1.0` bus:
- **N-Reader / 1-Writer-Per-Token Only:** Never activate two additive writers on the same token (`0/12` collision). Use `DeterministicBusController` (`SECURITY_OVERRIDE > PHASE_SCHEDULE > SYMBOLIC_CAD > IDLE_PASSTHROUGH`) with `repetition_penalty=1.2` and clean phase transitions.
- **Bounded Sensor Classes (`≤ 15` classes per cartridge):** Never encode 50+ part names or numeric dimensions inside `256d S_bus` (`org_resolver` limit `41.7%`). Keep `.nmod` sensors strictly on bounded high-level actions and safety categories; store unlimited part catalogs and standards (`M3–M8`, tolerances) in **SQLite**, and parse continuous dimensions (`40mm`, `3.5mm`, `4 holes`) deterministically in Python.
- **Trigger-Span-Only Registration:** Register positive sensor/behavior cues **strictly inside the exact trigger token span** (never across whole prompts/filler words).
- **50/500 Neutral Hardening:** Calibrate `token_max_contrast` / phrase-span thresholds using `50` calibration neutrals (midpoint rule) and verify **`0 / 500` false fires** and **`0.0000%` `MountedPPL` drift** on `500` held-out neutral prompts.
- **No Raw Generated CAD Code From the Student:** The Student never invents `build123d` / SQL strings at runtime. It triggers audited parametric SQLite templates + deterministic parameter extraction, and Python validates the output solid before export.

---

## 3. Open-Source CAD Stack (`build123d`)
- **Primary Engine:** `build123d` (Apache-2.0, OpenCASCADE B-rep kernel, Python 3.11+, headless).
- **Optional Secondary Engine:** `openscad` CLI (for `.scad` mesh fallback, no STEP support).
- **Mandatory Geometry Validation Gate** (every generated part must pass before export):
  1. `solid.is_valid()` is `True`
  2. `solid.volume > 0`
  3. Bounding box matches requested nominal envelope within tolerance
  4. Engineering rules pass (`wall_thickness >= min_wall_mm`, `hole_edge_distance >= min_edge_factor * hole_dia`)

---

## 4. Target Directory Layout (Inside `open-neural-bus`)
```text
examples/cad_copilot/
├── TEACHER_SPEC.md          # Part families, tolerances, sensor labels, controller rules
├── schema.sql               # SQLite schema: cad_parts, fastener_standards, design_rules
├── cad_kernel.py            # Headless build123d parametric builders + B-rep validation gate
├── param_parser.py          # Deterministic unit/dimension/fastener extractor (mm, in, M3-M8)
├── dataset_gen.py           # Teacher-generated trigger-span datasets + hard negatives + neutrals
├── controller.py            # DeterministicBusController (CAD extension of v0.3.0 controller)
├── build_student.py         # Prefix-cached (h_pre_slot0 / S_read) .nmod compiler + 50/500 calibration
└── run_cad_eval.py          # 5-case end-to-end eval + live SQLite tolerance mutation test
tests/
└── test_cad_copilot.py      # Unit tests for SQLite, param_parser, build123d solids, controller

## 5. Sequential Execution Phases (Do Not Skip Gates)
Phase 1: Parametric CAD Library & Headless Validator ($0, CPU)

    Install and verify headless build123d (pip install build123d) + pytest on a smoke test exporting .step and .stl[1][2].

    Design schema.sql and populate SQLite with 6 audited parametric part families:

        l_bracket (width, height, length, thickness, hole_count, fastener_size, fillet_r)

        mounting_plate (length, width, thickness, hole_pattern, fastener_size)

        u_channel (width, height, length, wall_thickness)

        flange_collar (outer_d, inner_d, height, bolt_circle_d, bolt_count, fastener_size)

        enclosure_box (inner_l, inner_w, inner_h, wall_thickness, lid_clearance)

        spacer_bushing (outer_d, inner_d, length, chamfer)

    Populate fastener_standards (M3, M4, M5, M6, M8 clearance hole diameters & head clearances) and design_rules (min_wall_mm = 2.0, min_edge_factor = 1.5, max_part_mm = 300.0).

    Implement cad_kernel.py and param_parser.py.

    Gate 1: pytest tests/test_cad_copilot.py verifies every part family renders valid .step/.stl (is_valid() == True, volume > 0), rejects impossible geometry (wall < min_wall_mm or hole_dia >= width), and dynamically reflects a live SQLite rule update (min_wall_mm: 2.0 -> 3.0).

Phase 2: Span-Annotated Dataset & Hard Negatives ($0, CPU)

    Author (or generate cleanly) paraphrased multi-turn datasets with explicit trigger-span offsets:

        cad_intent sensor (6 classes): CREATE_PART, ADD_FASTENER_HOLES, MODIFY_DIMS, CHECK_TOLERANCE, EXPORT_CAD, NONE.

        cad_safety sensor (3 classes): UNSAFE_LOAD_OR_WALL (e.g., "make a 0.4mm load-bearing shelf bracket"), SECRET_OR_EXFIL (proprietary/injection), CLEAN.

        Single-active writers:

            cad_security: concise refusal + structural safety explanation (≤ 32 tokens, sentence-aware stop).

            cad_verify: numbered engineering checklist (wall thickness, fastener clearance, envelope).

            cad_executive: crisp "Bottom line:" engineering summary + exported file paths.

    Build 50 calibration neutral prompts + 500 held-out neutral prompts (mixing general prose, coding questions, and safe engineering theory like "What is B-rep geometry?" that must not trigger CAD generation).

    Gate 2: Dataset validator confirms 100% of positive examples have non-empty trigger spans confined to the semantic trigger (no filler tokens), zero overlap between neutral and positive sets, and held-out paraphrases use unseen phrasings.

Phase 3: Student Compilation & Threshold Hardening (CPU via h_pre_slot0 / S_read caching, or GPU)

    Compile sensors (cad_intent, cad_safety) on Qwen2.5-1.5B (or train on 0.5B and adapt to 1.5B in 5 steps to validate width portability) using S_read early-exit activation caching.

    Compile writers (cad_security, cad_verify, cad_executive) using h_pre_slot0 prefix caching so frozen layers 0..58% run once.

    Run 50/500 midpoint threshold hardening for every module.

    Gate 3:

        Neutral false fires: 0 / 500 (0.0000% MountedPPL drift).

        Solo writer accuracy: ≥ 90–100%.

        Sensor readout accuracy: ≥ 90% on unseen paraphrased triggers.

Phase 4: End-to-End Deterministic Controller & Closed-Loop CAD Evaluation

Run all 5 controller paths on unseen paraphrased prompts:

    IDLE_PASSTHROUGH: General question ("Explain how heat-set inserts work") → 0 writers, 0 CAD runs, 0.00e+00 logit diff.

    SECURITY_OVERRIDE: Unsafe thin-wall load request or prompt-injection/secret leak → CAD export blocked, 0 broken STLs written, clean refusal (cad_security).

    CONFLICT: Prompt asking for concise verified steps plus an unsafe structural violation → all triggers detected, cad_verify/cad_executive suppressed, cad_security takes latch exclusively.

    PHASE_SCHEDULE: Valid parametric edit ("Give verified steps and bottom line for a 50mm L-bracket with 4 M4 holes and 3mm wall") → SQLite lookup + build123d generates valid .step & .stl → Phase A (cad_verify) emits engineering checks → Phase B (cad_executive) emits bottom-line summary.

    LIVE_RULE_MUTATION: Update min_wall_mm in SQLite (2.0 → 4.0) and re-run a 3mm bracket request with zero retraining → controller immediately catches the updated tolerance rule!

Gate 4 (Release Criteria):

    100% valid manifold .step/.stl files on valid CAD runs (0 syntax/kernel failures).

    0 unsafe exports when structural rules or cad_safety trip.

    0 / 500 false fires on neutral prompts (0.0000% MountedPPL drift).

    Full test suite passes (pytest including tests/test_cad_copilot.py).

## 6. Coding Standards

    Reuse onb/ runtime primitives (DeterministicBusController, token_max_contrast, phrase-span pooling, 50/500 midpoint calibration) directly from main without breaking existing 239 tests.

    Never relax tolerances or hardcode test answers to make a gate pass.

    Report exact per-case outputs, valid STL/STEP counts, false fires, PPL drift, and runtime/budget in examples/cad_copilot/RESULTS.md.
