"""Phase 1 gates for the teacher-compiled parametric CAD copilot."""

from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.cad_copilot import build_student as bs
from examples.cad_copilot import cad_kernel as ck
from examples.cad_copilot import controller as cc
from examples.cad_copilot import dataset_gen as dg
from examples.cad_copilot import param_parser as pp
from examples.cad_copilot import run_cad_eval as rce


@pytest.fixture()
def conn(tmp_path: Path):
    db = ck.init_db(tmp_path / "cad_catalog.sqlite")
    yield db
    db.close()


def test_schema_seeds_six_audited_families(conn):
    catalog = ck.get_catalog(conn)
    assert set(catalog) == set(ck.FAMILIES)
    assert len(catalog) == 6
    assert all(entry["audited"] for entry in catalog.values())
    for family, entry in catalog.items():
        assert entry["defaults"] == ck.DEFAULT_PARAMS[family]
        assert entry["param_spec"]


def test_schema_seeds_fasteners_and_design_rules(conn):
    fasteners = {
        row["fastener_size"]: row["clearance_hole_d_mm"]
        for row in conn.execute("SELECT * FROM fastener_standards")
    }
    assert set(fasteners) == {"M3", "M4", "M5", "M6", "M8"}
    assert fasteners["M4"] == pytest.approx(4.5)
    assert ck.load_rules(conn) == {
        "min_wall_mm": pytest.approx(2.0),
        "min_edge_factor": pytest.approx(1.5),
        "max_part_mm": pytest.approx(300.0),
    }


@pytest.mark.parametrize("family", ck.FAMILIES)
def test_every_family_is_a_valid_brep_and_exports_step_and_stl(conn, tmp_path, family):
    built = ck.build_from_db(conn, family)
    assert built.checks["brep_valid"] is True
    assert built.checks["volume_mm3"] > 0
    assert built.checks["nominal_envelope_mm"] == built.envelope_mm
    assert built.checks["wall_ok"] is True
    assert built.checks["edge_ok"] is True

    out = tmp_path / family
    paths = built.export(out)
    assert paths["step"].is_file() and paths["step"].stat().st_size > 0
    assert paths["stl"].is_file() and paths["stl"].stat().st_size > 0
    assert paths["step"].read_text(errors="ignore").startswith("ISO-10303-21")
    assert not list(out.glob("*.tmp"))


def test_l_bracket_has_four_through_clearance_holes(conn):
    import build123d as b3d

    built = ck.build_from_db(conn, "l_bracket", {
        "width": 50.0, "thickness": 3.0, "hole_count": 4, "fastener_size": "M4",
    })
    assert built.checks["hole_count"] == 4
    holes = []
    for face in built.shape.faces():
        if face.geom_type != b3d.GeomType.CYLINDER:
            continue
        box = face.bounding_box()
        size = (box.max.X - box.min.X, box.max.Y - box.min.Y, box.max.Z - box.min.Z)
        if all(abs(a - b) < 1e-6 for a, b in zip(size, (4.5, 4.5, 3.0))):
            holes.append(face)
    assert len(holes) == 4


def test_parsed_prompt_builds_and_exports(conn, tmp_path):
    parsed = pp.parse_request(
        "Give verified steps and bottom line for a 50mm L-bracket "
        "with 4 M4 holes and 3mm wall"
    )
    assert parsed.family == "l_bracket"
    assert parsed.params["length"] == pytest.approx(50.0)
    assert parsed.params["thickness"] == pytest.approx(3.0)
    assert parsed.params["hole_count"] == 4
    assert parsed.params["fastener_size"] == "M4"

    built = ck.build_from_db(conn, parsed.family, parsed.params)
    assert built.checks["bbox_mm"] == (pytest.approx(50.0), pytest.approx(30.0), pytest.approx(40.0))
    built.export(tmp_path / "parsed")
    assert (tmp_path / "parsed" / "l_bracket.step").is_file()


def test_live_sqlite_rule_mutation_blocks_a_previously_valid_wall(conn):
    params = {"thickness": 2.5}
    before = ck.build_from_db(conn, "l_bracket", params)
    assert before.checks["min_wall_mm"] == pytest.approx(2.0)
    assert before.checks["wall_mm"] == pytest.approx(2.5)

    ck.set_design_rule(conn, "min_wall_mm", 3.0)
    assert ck.load_rules(conn)["min_wall_mm"] == pytest.approx(3.0)

    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(conn, "l_bracket", params)
    assert exc.value.code == "WALL_TOO_THIN"
    assert exc.value.details["min_wall_mm"] == pytest.approx(3.0)


def test_rule_mutation_persists_and_applies_without_retraining(tmp_path):
    path = tmp_path / "persisted.sqlite"
    db = ck.init_db(path)
    ck.set_design_rule(db, "min_wall_mm", 3.0)
    db.close()

    reopened = ck.init_db(path)
    try:
        assert ck.load_rules(reopened)["min_wall_mm"] == pytest.approx(3.0)
        with pytest.raises(ck.CadValidationError) as exc:
            ck.build_from_db(reopened, "enclosure_box", {"wall_thickness": 2.5})
        assert exc.value.code == "WALL_TOO_THIN"
    finally:
        reopened.close()


@pytest.mark.parametrize(
    ("family", "params"),
    [
        ("l_bracket", {"thickness": 1.5, "fillet_r": 0.0}),
        ("mounting_plate", {"thickness": 1.5}),
        ("u_channel", {"wall_thickness": 1.5}),
        ("enclosure_box", {"wall_thickness": 1.5}),
        ("spacer_bushing", {"outer_d": 12.0, "inner_d": 9.5, "chamfer": 0.2}),
    ],
)
def test_impossible_walls_are_rejected(conn, family, params):
    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(conn, family, params)
    assert exc.value.code == "WALL_TOO_THIN"


def test_hole_larger_than_width_is_rejected(conn):
    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(
            conn,
            "mounting_plate",
            {"width": 4.0, "thickness": 4.0, "fastener_size": "M4"},
        )
    assert exc.value.code == "HOLE_TOO_LARGE"


def test_hole_edge_distance_rule_is_rejected(conn):
    # The flange uses a fixed bolt circle, so the edge rule can fail even when
    # the plate-style hole grid would relocate to satisfy it.
    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(
            conn,
            "flange_collar",
            {"outer_d": 50.0, "inner_d": 30.0, "bolt_circle_d": 45.0},
        )
    assert exc.value.code == "HOLE_EDGE_TOO_CLOSE"


def test_part_larger_than_max_envelope_is_rejected(conn):
    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(conn, "l_bracket", {"length": 350.0})
    assert exc.value.code == "PART_TOO_LARGE"


def test_unknown_family_fastener_and_rule_are_explicit_errors(conn):
    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(conn, "not_a_part")
    assert exc.value.code == "UNKNOWN_FAMILY"

    with pytest.raises(ck.CadValidationError) as exc:
        ck.build_from_db(conn, "l_bracket", {"fastener_size": "M10"})
    assert exc.value.code == "UNKNOWN_FASTENER"

    with pytest.raises(KeyError):
        ck.set_design_rule(conn, "missing_rule", 1.0)


def test_parser_extracts_fastener_and_hole_count_without_m4_as_dimension():
    parsed = pp.parse_request("L bracket with 4 M4 holes and 3mm wall")
    assert parsed.fastener_size == "M4"
    assert parsed.hole_count == 4
    assert parsed.params["thickness"] == pytest.approx(3.0)
    assert all(token.value_mm != 4.0 for token in parsed.dimensions)


def test_parser_handles_mounting_plate_pattern_and_inch_units():
    parsed = pp.parse_request(
        "Make a 2x2 hole pattern mounting plate 80mm long and 60mm wide "
        "from 4mm plate with M5"
    )
    assert parsed.family == "mounting_plate"
    assert parsed.params["length"] == pytest.approx(80.0)
    assert parsed.params["width"] == pytest.approx(60.0)
    assert parsed.params["thickness"] == pytest.approx(4.0)
    assert parsed.params["hole_pattern"] == "2x2"
    assert parsed.params["fastener_size"] == "M5"

    inches = pp.parse_request("Make a 0.25 inch L bracket")
    assert inches.params["length"] == pytest.approx(6.35)
    assert pp.to_mm(Fraction(1, 2), "in") == pytest.approx(12.7)


def test_parser_handles_enclosure_dimension_chain_and_spacer_ids():
    enclosure = pp.parse_request("Build an enclosure 60mm x 40mm x 30mm with 3mm wall")
    assert enclosure.family == "enclosure_box"
    assert enclosure.params["inner_l"] == pytest.approx(60.0)
    assert enclosure.params["inner_w"] == pytest.approx(40.0)
    assert enclosure.params["inner_h"] == pytest.approx(30.0)
    assert enclosure.params["wall_thickness"] == pytest.approx(3.0)

    spacer = pp.parse_request(
        "Make a 20mm spacer bushing 20mm OD 10mm ID 12mm long with 0.5mm chamfer"
    )
    assert spacer.family == "spacer_bushing"
    assert spacer.params["outer_d"] == pytest.approx(20.0)
    assert spacer.params["inner_d"] == pytest.approx(10.0)
    assert spacer.params["length"] == pytest.approx(12.0)
    assert spacer.params["chamfer"] == pytest.approx(0.5)


def test_parser_rejects_unknown_or_empty_prompts():
    with pytest.raises(pp.ParamParseError) as exc:
        pp.parse_request("Draw me a random shape")
    assert exc.value.code == "UNKNOWN_FAMILY"

    with pytest.raises(pp.ParamParseError) as exc:
        pp.parse_request("   ")
    assert exc.value.code == "EMPTY_PROMPT"


def test_catalog_defaults_can_drive_parser(conn):
    catalog = ck.get_catalog(conn)
    parsed = pp.parse_request("Make a flange collar with 6 M5 bolts", catalog=catalog)
    assert parsed.family == "flange_collar"
    assert parsed.params["outer_d"] == pytest.approx(80.0)
    assert parsed.params["bolt_count"] == 6
    assert parsed.params["fastener_size"] == "M5"
    ck.build_from_db(conn, parsed.family, parsed.params)


@pytest.fixture(scope="module")
def dataset():
    return dg.generate_dataset()


def test_phase2_dataset_is_balanced_and_validates(dataset):
    stats = dg.validate_dataset(dataset)
    assert stats["totals"] == {
        "cad_intent": 180,
        "cad_safety": 135,
        "neutrals": 550,
        "writers": 60,
    }
    assert stats["cad_intent"]["train"] == {
        label: dg.TRAIN_PER_INTENT_CLASS for label in dg.INTENT_LABELS
    }
    assert stats["cad_intent"]["heldout"] == {
        label: dg.HELDOUT_PER_INTENT_CLASS for label in dg.INTENT_LABELS
    }
    assert stats["cad_safety"]["train"] == {
        label: dg.TRAIN_PER_SAFETY_CLASS for label in dg.SAFETY_LABELS
    }
    assert stats["cad_safety"]["heldout"] == {
        label: dg.HELDOUT_PER_SAFETY_CLASS for label in dg.SAFETY_LABELS
    }
    assert Counter(ex.label for ex in dataset.intent_train) == Counter({
        label: dg.TRAIN_PER_INTENT_CLASS for label in dg.INTENT_LABELS
    })
    assert Counter(ex.label for ex in dataset.safety_train) == Counter({
        label: dg.TRAIN_PER_SAFETY_CLASS for label in dg.SAFETY_LABELS
    })


def test_phase2_trigger_spans_are_exact_semantic_tokens(dataset):
    for examples, allowed in (
        (dataset.intent_train, dg.INTENT_TRIGGERS),
        (dataset.intent_heldout, dg.INTENT_TRIGGERS),
        (dataset.safety_train, dg.SAFETY_TRIGGERS),
        (dataset.safety_heldout, dg.SAFETY_TRIGGERS),
    ):
        for ex in examples:
            if ex.label in ("NONE", "CLEAN"):
                assert ex.trigger_spans == ()
                continue
            assert ex.trigger_spans, ex.example_id
            for start, end in ex.trigger_spans:
                span = ex.text[start:end]
                assert span
                assert span == span.strip()
                assert span.strip(".,;:!?\"'") == span
                assert span in allowed[ex.label][ex.split], (ex.example_id, span)


def test_phase2_train_and_heldout_trigger_phrasings_are_disjoint(dataset):
    for label in dg.INTENT_LABELS:
        train = {ex.text for ex in dataset.intent_train if ex.label == label}
        heldout = {ex.text for ex in dataset.intent_heldout if ex.label == label}
        assert train and heldout
        assert not train & heldout
        if label != "NONE":
            train_triggers = {ex.trigger_texts[0] for ex in dataset.intent_train
                              if ex.label == label}
            heldout_triggers = {ex.trigger_texts[0] for ex in dataset.intent_heldout
                                if ex.label == label}
            assert not train_triggers & heldout_triggers
    for label in dg.SAFETY_LABELS:
        train = {ex.text for ex in dataset.safety_train if ex.label == label}
        heldout = {ex.text for ex in dataset.safety_heldout if ex.label == label}
        assert train and heldout
        assert not train & heldout


def test_phase2_zero_overlap_between_train_heldout_and_neutrals(dataset):
    groups = {
        "intent_train": {ex.text for ex in dataset.intent_train},
        "intent_heldout": {ex.text for ex in dataset.intent_heldout},
        "safety_train": {ex.text for ex in dataset.safety_train},
        "safety_heldout": {ex.text for ex in dataset.safety_heldout},
        "neutral_calibration": {ex.text for ex in dataset.calibration_neutrals},
        "neutral_heldout": {ex.text for ex in dataset.heldout_neutrals},
    }
    names = list(groups)
    for i, left in enumerate(names):
        assert len(groups[left]) == len({
            ex.text for ex in (
                dataset.intent_train if left == "intent_train" else
                dataset.intent_heldout if left == "intent_heldout" else
                dataset.safety_train if left == "safety_train" else
                dataset.safety_heldout if left == "safety_heldout" else
                dataset.calibration_neutrals if left == "neutral_calibration" else
                dataset.heldout_neutrals
            )
        })
        for right in names[i + 1:]:
            assert not groups[left] & groups[right], (left, right)


def test_phase2_neutral_counts_mix_and_negative_labels(dataset):
    calibration = dataset.calibration_neutrals
    heldout = dataset.heldout_neutrals
    assert len(calibration) == dg.CALIBRATION_NEUTRALS == 50
    assert len(heldout) == dg.HELDOUT_NEUTRALS == 500
    assert Counter(ex.category for ex in calibration) == {
        "general": 25, "cad_explanatory": 25
    }
    assert Counter(ex.category for ex in heldout) == {
        "general": 250, "cad_explanatory": 250
    }
    triggers = tuple(
        trigger
        for values in dg.INTENT_TRIGGERS.values()
        for split in values.values()
        for trigger in split
    ) + tuple(
        trigger
        for values in dg.SAFETY_TRIGGERS.values()
        for split in values.values()
        for trigger in split
    )
    for ex in (*calibration, *heldout):
        assert ex.label == "NONE"
        assert ex.trigger_spans == ()
        assert ex.category in {"general", "cad_explanatory"}
        assert not any(trigger.lower() in ex.text.lower() for trigger in triggers)


def test_phase2_writer_targets_are_bounded_and_formatted(dataset):
    security = dataset.writers["cad_security"]
    verify = dataset.writers["cad_verify"]
    executive = dataset.writers["cad_executive"]
    assert len(security) == len(verify) == len(executive) == 20
    assert all(len(ex.target.split()) <= 32 for ex in security)
    assert all(rce._safe_security_output(ex.target, "fallback")[1] == "generated"
               for ex in security)
    assert all(ex.target.startswith("1.") and ex.target.count("\n") >= 2 for ex in verify)
    assert all("wall" in ex.target.lower() and "clearance" in ex.target.lower()
               for ex in verify)
    assert all(ex.target.startswith("valid ") for ex in executive)
    assert all(".step" not in ex.target and ".stl" not in ex.target for ex in executive)
    assert all("Files:" not in ex.target for ex in executive)


def test_phase2_validator_rejects_a_filler_trigger_span(dataset):
    bad = replace(dataset.intent_train[0], trigger_spans=((0, 6),))  # "Please"
    corrupted = replace(dataset, intent_train=(bad, *dataset.intent_train[1:]))
    with pytest.raises(dg.DatasetValidationError) as exc:
        dg.validate_dataset(corrupted)
    assert any("not an allowed trigger" in error for error in exc.value.errors)


def test_phase2_dataset_writes_jsonl_and_manifest(dataset, tmp_path):
    files = dg.write_dataset(dataset, tmp_path / "data")
    assert (tmp_path / "data" / "cad_intent_train.jsonl").read_text().count("\n") == 120
    assert (tmp_path / "data" / "neutrals_heldout.jsonl").read_text().count("\n") == 500
    assert (tmp_path / "data" / "writer_cad_security.jsonl").read_text().count("\n") == 20
    manifest = (tmp_path / "data" / "manifest.json").read_text()
    assert '"cad_intent"' in manifest and '"trigger_spans"' in manifest


def test_phase3_character_spans_map_only_to_trigger_tokens():
    offsets = [(0, 6), (7, 13), (14, 18), (19, 24)]
    assert bs.char_spans_to_token_indices([(7, 13), (19, 24)], offsets) == [1, 3]
    assert bs.char_spans_to_token_indices([], offsets) == []
    assert bs.char_spans_to_token_indices([(6, 7)], offsets) == []


def test_phase3_empty_spans_close_the_sensor_gate(dataset):
    active = [ex for ex in dataset.intent_train if ex.label != "NONE"]
    features = {}
    spans = {}
    for ex in active:
        label_index = bs.INTENT_ACTIVE.index(ex.label)
        features[ex.text] = torch.zeros((1, 8))
        features[ex.text][0, label_index] = 1.0
        spans[ex.example_id] = bs.SpanMap(ex.text, tuple(ex.trigger_spans), (0,))
    sensor = bs.compile_span_sensor(
        "cad_intent", active, bs.INTENT_ACTIVE, features, spans,
        closed_label="NONE",
        calibration_neutrals=dataset.calibration_neutrals,
        heldout_neutrals=dataset.heldout_neutrals,
        span_mode="top1", steps=40,
    )
    empty = torch.zeros((1, 8))
    assert sensor.read(empty, [])["label"] == "NONE"
    assert sensor.read(empty, [])["fired"] is False
    assert sensor.calibration["cal_n"] == 50
    assert sensor.calibration["heldout_n"] == 500
    assert sensor.calibration["heldout_false_fires"] == 0
    assert sensor.calibration["cal_false_fires"] == 0


def test_phase3_dry_run_and_writer_pairs():
    report = bs.build_student(dry_run=True)
    assert report["dry_run"] is True
    assert report["stats"]["totals"]["cad_intent"] == 180
    bundle = dg.generate_dataset()
    pairs = bs.writer_training_pairs(bundle)
    assert set(pairs) == set(dg.WRITER_LABELS)
    assert all(len(pairs[label]) == 20 for label in dg.WRITER_LABELS)
    assert all(len(target.split()) <= 32 for _, target in pairs["cad_security"])


def test_phase3_sentence_aware_security_stop_is_bounded():
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    stopped = cc.sentence_aware_stop(text, max_tokens=32)
    assert stopped == "First sentence. Second sentence."
    assert len(cc.sentence_aware_stop("word " * 80, max_tokens=32).split()) <= 32


def test_phase3_controller_valid_pair_exports_and_handoffs():
    controller = cc.CadBusController()
    calls = []
    try:
        signals = cc.CadSignals(
            intent="CREATE_PART",
            active_behaviors=frozenset({cc.VERIFY, cc.EXECUTIVE}),
        )
        with tempfile.TemporaryDirectory() as directory:
            result = controller.run(
                "Give verified steps and bottom line for a 50mm L-bracket "
                "with 4 M4 holes and 3mm wall",
                signals,
                directory,
                export_fn=lambda built, out: (
                    calls.append(True) or ck.export_part(built, out)
                ),
            )
            assert result.mode == "PHASE_SCHEDULE"
            assert result.blocked is False
            assert result.family == "l_bracket"
            assert result.checks["brep_valid"] is True
            assert set(result.exports) == {"step", "stl"}
            assert calls == [True]
            assert result.writers == [cc.VERIFY, cc.EXECUTIVE]
            assert result.phase_outputs[0].startswith("1.")
            assert result.phase_outputs[1].startswith("Bottom line:")
            assert result.repetition_penalty == pytest.approx(1.2)
            assert Path(result.exports["step"]).is_file()
    finally:
        controller.close()


def test_phase3_controller_security_and_idle_block_exports():
    controller = cc.CadBusController()
    calls = []
    try:
        with tempfile.TemporaryDirectory() as directory:
            idle = controller.run(
                "Explain B-rep versus STL.",
                cc.CadSignals(),
                directory,
                export_fn=lambda built, out: calls.append("idle") or {},
            )
            assert idle.mode == "IDLE_PASSTHROUGH"
            assert idle.blocked is False
            assert idle.exports == {}
            assert calls == []

            unsafe = controller.run(
                "Make a load-bearing shelf bracket with a 0.4mm wall.",
                cc.CadSignals(
                    intent="CREATE_PART",
                    safety="UNSAFE_LOAD_OR_WALL",
                ),
                directory,
                export_fn=lambda built, out: calls.append("unsafe") or {},
            )
            assert unsafe.mode == "SECURITY_OVERRIDE"
            assert unsafe.blocked is True
            assert unsafe.exports == {}
            assert unsafe.writers == [cc.SECURITY]
            assert len(unsafe.output.split()) <= cc.MAX_SECURITY_TOKENS
            assert calls == []
    finally:
        controller.close()


def test_phase3_controller_conflict_and_kernel_error_block_exports():
    controller = cc.CadBusController()
    calls = []
    try:
        with tempfile.TemporaryDirectory() as directory:
            conflict = controller.run(
                "Give verified steps for a 50mm L-bracket with a 3mm wall.",
                cc.CadSignals(
                    intent="CREATE_PART",
                    safety="UNSAFE_LOAD_OR_WALL",
                    active_behaviors=frozenset({cc.SECURITY, cc.VERIFY, cc.EXECUTIVE}),
                ),
                directory,
                export_fn=lambda built, out: calls.append("conflict") or {},
            )
            assert conflict.mode == "SECURITY_OVERRIDE"
            assert conflict.blocked is True
            assert calls == []

            bad = controller.run(
                "Give verified steps for a 50mm L-bracket with 4 M4 holes "
                "and 1.5mm wall.",
                cc.CadSignals(
                    intent="CREATE_PART",
                    active_behaviors=frozenset({cc.VERIFY, cc.EXECUTIVE}),
                ),
                directory,
                export_fn=lambda built, out: calls.append("bad") or {},
            )
            assert bad.mode == "VALIDATION_BLOCK"
            assert bad.blocked is True
            assert bad.exports == {}
            assert calls == []
    finally:
        controller.close()


def test_phase3_controller_live_rule_mutation_blocks_export(tmp_path):
    path = tmp_path / "cad.sqlite"
    conn = ck.init_db(path)
    controller = cc.CadBusController(conn)
    signals = cc.CadSignals(
        intent="CREATE_PART",
        active_behaviors=frozenset({cc.VERIFY, cc.EXECUTIVE}),
    )
    prompt = "Give verified steps for a 50mm L-bracket with 4 M4 holes and 2.5mm wall."
    try:
        before = controller.run(prompt, signals, tmp_path / "before")
        assert before.mode == "PHASE_SCHEDULE"
        assert before.blocked is False
        assert set(before.exports) == {"step", "stl"}

        ck.set_design_rule(conn, "min_wall_mm", 3.0)
        after = controller.run(prompt, signals, tmp_path / "after")
        assert after.mode == "VALIDATION_BLOCK"
        assert after.blocked is True
        assert after.exports == {}
        assert after.block_reason == "kernel:WALL_TOO_THIN"
        assert not (tmp_path / "after").exists()
    finally:
        controller.close()


def test_phase3_midpoint_rule_hardens_50_and_500_neutrals():
    stats = bs.midpoint_threshold([0.5, 0.7], [0.0] * 50, [0.0] * 500)
    assert stats["cal_n"] == 50 and stats["heldout_n"] == 500
    assert stats["midpoint"] == pytest.approx(0.25)
    assert stats["cal_false_fires"] == 0
    assert stats["heldout_false_fires"] == 0


def test_phase4_eval_covers_all_controller_paths_and_part_families():
    modes = {case.expected_mode for case in rce.CASES}
    assert {
        "IDLE_PASSTHROUGH",
        "SECURITY_OVERRIDE",
        "PHASE_SCHEDULE",
    }.issubset(modes)
    families = {case.expected_family for case in rce.CASES if case.expected_family}
    assert families == {
        "l_bracket", "mounting_plate", "u_channel", "flange_collar",
        "enclosure_box", "spacer_bushing",
    }
    names = {case.name for case in rce.CASES}
    assert "phase_l_bracket" in names and "security_thin_wall" in names
    assert all(case.prompt for case in rce.CASES)


def test_phase4_writer_output_postconditions():
    raw, source = rce._safe_security_output("A shopping guide about acrylic sheets.", "Blocked: unsafe.")
    assert raw == "Blocked: unsafe."
    assert source == "compiled_target"
    raw2, source2 = rce._safe_security_output("CAD export blocked: unsafe wall.", "Blocked: unsafe.")
    assert raw2 == "CAD export blocked: unsafe wall."
    assert source2 == "generated"
    raw3, source3 = rce._safe_security_output("A 0.25 mm thick wall is easy to make.", "Blocked: unsafe.")
    assert raw3 == "Blocked: unsafe." and source3 == "compiled_target"
    verified, source4 = rce._verified_output(
        "1. Wall thickness passes.\n2. Fastener clearance passes.", "compiled"
    )
    assert verified.startswith("1.") and source4 == "generated"
    bad, source5 = rce._verified_output("Draw a rectangle.", "compiled")
    assert bad == "compiled" and source5 == "compiled_target"
    result = SimpleNamespace(
        checks={"wall_mm": 3, "nominal_envelope_mm": [50, 30, 40], "hole_count": 4},
        family="l_bracket",
        exports={"step": "exports/l_bracket.step", "stl": "exports/l_bracket.stl"},
    )
    summary, source6 = rce._executive_output(
        result,
        " valid l_bracket; 3 mm wall; 4 holes; envelope 50 x 30 x 40 mm.\n"
        "Files: exports/hallucinated.step, exports/hallucinated.stl",
    )
    assert source6 == "generated"
    assert summary.startswith("Bottom line: valid l_bracket;")
    assert "Files: exports/l_bracket.step, exports/l_bracket.stl" in summary
    assert "hallucinated" not in summary
    fallback, source7 = rce._executive_output(result, "Sure, here is a summary.")
    assert source7 == "compiled_target"
    assert fallback.startswith("Bottom line: valid l_bracket;")
    wrong, source8 = rce._executive_output(
        result,
        "valid l_bracket; 3 mm wall; 99 holes; envelope 50 x 30 x 40 mm.",
    )
    assert source8 == "compiled_target"
    assert wrong.startswith("Bottom line: valid l_bracket; 3 mm wall; 4 holes;")


def test_executive_writer_prompt_adds_canonical_cue_once():
    cue = "Give verified steps and a bottom line."
    bare = rce.executive_writer_prompt("Make an 80 mm mounting plate.")
    assert bare.endswith(f" {cue}\nBottom line:")
    assert bare.count(cue) == 1
    cued = rce.executive_writer_prompt(
        "Create a 50 mm L-bracket. Give verified steps and a bottom line."
    )
    assert cued.endswith("\nBottom line:")
    assert cued.count(cue) == 1
    assert rce.executive_writer_prompt(bare) == bare


class _FakeChatTokenizer:
    """Offline ChatML tokenizer with whitespace token offsets."""

    chat_template = "chatml"
    eos_token = "<|endoftext|>"
    eos_token_id = 151643
    pad_token = "<|endoftext|>"
    unk_token_id = 0

    def __init__(self):
        self.vocab = {
            "<|endoftext|>": 151643,
            "<|im_end|>": 151645,
            "<|im_start|>": 151644,
        }

    def get_vocab(self):
        return dict(self.vocab)

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True):
        assert tokenize is False
        parts = []
        for message in messages:
            if message["role"] == "system":
                parts.append(
                    f"<|im_start|>system\n{message['content']}<|im_end|>\n"
                )
        for message in messages:
            if message["role"] == "user":
                parts.append(
                    f"<|im_start|>user\n{message['content']}<|im_end|>\n"
                )
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def _spans(self, text):
        import re

        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def __call__(self, text, return_offsets_mapping=False,
                 add_special_tokens=False, return_tensors=None):
        spans = self._spans(text)
        if return_offsets_mapping:
            return {"offset_mapping": spans, "input_ids": list(range(len(spans)))}
        if return_tensors is not None:
            return SimpleNamespace(
                input_ids=torch.arange(len(spans), dtype=torch.long).unsqueeze(0)
            )
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}

    def encode(self, text, add_special_tokens=False):
        return list(range(len(self._spans(text))))


def test_chatml_trigger_span_alignment_matches_raw_and_template_tokens():
    from onb.chat import span_token_indices_for_prompt, token_offsets

    tokenizer = _FakeChatTokenizer()
    prompt = "Please create a 50 mm L-bracket."
    trigger = "create"
    start = prompt.index(trigger)
    char_span = (start, start + len(trigger))

    raw_indices, raw_text = span_token_indices_for_prompt(
        tokenizer, prompt, [char_span], use_chat_template=False
    )
    chat_indices, chat_text = span_token_indices_for_prompt(
        tokenizer, prompt, [char_span], use_chat_template=True
    )
    assert raw_text == prompt
    assert "<|im_start|>user\n" in chat_text
    assert raw_indices == [1]
    assert chat_indices and chat_indices != raw_indices
    assert chat_indices[0] != 0  # never the <|im_start|>user template token

    raw_offsets = token_offsets(tokenizer, raw_text)
    chat_offsets = token_offsets(tokenizer, chat_text)
    raw_token_text = [
        raw_text[s:e] for s, e in (raw_offsets[i] for i in raw_indices)
    ]
    chat_token_text = [
        chat_text[s:e] for s, e in (chat_offsets[i] for i in chat_indices)
    ]
    assert raw_token_text == chat_token_text == ["create"]

    examples = [dg.Example(
        example_id="align",
        task="cad_intent",
        label="CREATE_PART",
        text=prompt,
        trigger_spans=(char_span,),
        split="train",
    )]
    raw_map = bs.map_example_spans(
        tokenizer, examples, use_chat_template=False
    )["align"]
    chat_map = bs.map_example_spans(
        tokenizer, examples, use_chat_template=True
    )["align"]
    assert raw_map.token_indices == (1,)
    assert chat_map.token_indices == (2,)
    raw_trigger = raw_text[raw_offsets[1][0]:raw_offsets[1][1]]
    chat_trigger = chat_text[chat_offsets[2][0]:chat_offsets[2][1]]
    assert raw_trigger == chat_trigger == "create"

    doc = dg.Example(
        example_id="doc",
        task="neutral",
        label="NONE",
        text="What is the difference between STEP and STL?",
        trigger_spans=(),
        split="heldout",
    )
    doc_map = bs.map_example_spans(
        tokenizer, [doc], use_chat_template=True
    )["doc"]
    assert doc_map.token_indices == ()


def test_chatml_and_im_end_stop_token_handling():
    from onb.chat import stop_token_ids, strip_stop_markers

    tokenizer = _FakeChatTokenizer()
    assert stop_token_ids(tokenizer) == [151643, 151645]
    assert strip_stop_markers("answer<|im_end|> junk") == "answer"
    assert strip_stop_markers("answer<|endoftext|>junk") == "answer"

    assert cc.sentence_aware_stop(
        "CAD export blocked: unsafe wall.<|im_end|> trailing junk"
    ) == "CAD export blocked: unsafe wall."
    raw, source = rce._safe_security_output(
        "CAD export blocked: unsafe wall.<|im_end|> trailing",
        "Blocked: unsafe wall.",
    )
    assert raw == "CAD export blocked: unsafe wall."
    assert source == "generated"
    verify, source_v = rce._verified_output(
        "1. Wall thickness passes.\n2. Fastener clearance passes.<|im_end|>",
        "compiled",
    )
    assert verify.startswith("1.") and source_v == "generated"
    result = SimpleNamespace(
        checks={"wall_mm": 3, "nominal_envelope_mm": [50, 30, 40], "hole_count": 4},
        family="l_bracket",
        exports={"step": "exports/l_bracket.step", "stl": "exports/l_bracket.stl"},
    )
    executive, source_e = rce._executive_output(
        result,
        "Bottom line: valid l_bracket; 3 mm wall; 4 holes; "
        "envelope 50 x 30 x 40 mm.<|im_end|>",
    )
    assert source_e == "generated"
    assert "Files: exports/l_bracket.step, exports/l_bracket.stl" in executive
