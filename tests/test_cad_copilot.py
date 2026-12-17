"""Phase 1 gates for the teacher-compiled parametric CAD copilot."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from examples.cad_copilot import cad_kernel as ck
from examples.cad_copilot import param_parser as pp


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
