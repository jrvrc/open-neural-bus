"""Offline Forge compiler validation and dry-run bundle tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from onb import forge as fg
from onb.cartridge import load_nmod
from examples.cad_copilot.build_student import SpanSensorBuild


def _raw_spec(**overrides):
    raw = {
        "name": "demo",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "chat_template": "auto",
        "sensors": [
            {
                "name": "cad_intent",
                "classes": {
                    "l_bracket": [
                        "Make an [SPAN]L bracket[/SPAN] please",
                        {
                            "text": "Create [SPAN]mounting bracket[/SPAN] part",
                            "split": "heldout",
                        },
                    ],
                    "NONE": ["Tell me about rust"],
                },
                "negative_labels": ["NONE"],
            }
        ],
        "writers": [
            {
                "name": "cad_executive",
                "steps": 36,
                "examples": [
                    {
                        "text": "Draft the final [SPAN]answer[/SPAN] now",
                        "target": "ok",
                    }
                ],
            }
        ],
        "neutrals": {"calibration_count": 50, "eval_count": 500},
    }
    raw.update(overrides)
    return raw


def test_parse_spec_converts_inline_spans_and_defaults():
    spec = fg.parse_spec(_raw_spec())
    assert spec.sensors[0].active_labels == ("l_bracket",)
    assert spec.sensors[0].negative_labels == ("NONE",)
    train = spec.sensors[0].train_examples[0]
    assert train.text == "Make an L bracket please"
    assert train.text[train.spans[0][0]:train.spans[0][1]] == "L bracket"
    held = spec.sensors[0].heldout_examples[0]
    assert held.text[held.spans[0][0]:held.spans[0][1]] == "mounting bracket"
    assert spec.neutrals.calibration_count == 50
    assert spec.neutrals.eval_count == 500


def test_parse_spec_supports_class_examples_aliases_and_split_maps():
    raw = _raw_spec()
    raw["sensors"] = [
        {
            "name": "alias_sensor",
            "active_classes": {"alpha": ["call me [SPAN]alpha[/SPAN] now"]},
            "class_examples": {"alpha": {"train": ["more [SPAN]alpha[/SPAN] text"]}},
            "negative_labels": ["NONE"],
            "negatives": ["nothing here"],
        }
    ]
    spec = fg.parse_spec(raw)
    assert spec.sensors[0].active_labels == ("alpha",)
    assert len(spec.sensors[0].examples) >= 2


def test_parse_spec_rejects_over_15_active_classes():
    raw = _raw_spec()
    classes = {
        f"class_{i}": [f"Use [SPAN]class_{i}[/SPAN] here"] for i in range(16)
    }
    raw["sensors"] = [
        {"name": "too_many", "classes": classes, "negative_labels": ["NONE"]}
    ]
    with pytest.raises(fg.ForgeSpecError, match="15"):
        fg.parse_spec(raw)


@pytest.mark.parametrize(
    "text",
    [
        "[SPAN]unclosed",
        "[SPAN]nested [SPAN]tag[/SPAN]",
        "[/SPAN]stray",
        "[SPAN]   [/SPAN]",
        "Please [SPAN]please[/SPAN] now",
    ],
)
def test_parse_spec_rejects_bad_or_filler_spans(text):
    raw = _raw_spec()
    raw["sensors"] = [
        {
            "name": "bad_span",
            "classes": {"alpha": [text]},
            "negative_labels": ["NONE"],
        }
    ]
    with pytest.raises(fg.ForgeSpecError):
        fg.parse_spec(raw)


def test_parse_spec_rejects_negative_span_and_split_overlap():
    raw = _raw_spec()
    raw["sensors"][0]["classes"]["NONE"] = ["bad [SPAN]free[/SPAN] neutral"]
    with pytest.raises(fg.ForgeSpecError, match="inactive class"):
        fg.parse_spec(raw)

    raw = _raw_spec()
    raw["sensors"][0]["classes"]["l_bracket"].append(
        {"text": "Make an [SPAN]L bracket[/SPAN] please", "split": "heldout"}
    )
    with pytest.raises(fg.ForgeSpecError, match="overlap"):
        fg.parse_spec(raw)


def test_parse_spec_rejects_absolute_paths_and_secrets_in_metadata():
    raw = _raw_spec(metadata={"artifact": "/tmp/secret.pt"})
    with pytest.raises(fg.ForgeSpecError, match="absolute path"):
        fg.parse_spec(raw)

    raw = _raw_spec(metadata={"token": "hf_abcdefghijklmnopqrstuvwxyz"})
    with pytest.raises(fg.ForgeSpecError, match="secret"):
        fg.parse_spec(raw)


def test_parse_spec_warns_for_many_steps_on_small_writer_dataset():
    raw = _raw_spec()
    raw["writers"][0]["steps"] = 51
    with pytest.warns(UserWarning, match="risk of memorization"):
        spec = fg.parse_spec(raw)
    assert any("risk of memorization" in w for w in spec.warnings)


def test_parse_spec_rejects_too_many_custom_neutrals():
    raw = _raw_spec()
    raw["neutrals"] = {
        "calibration_count": 50,
        "eval_count": 500,
        "calibration": [f"neutral text number {i}" for i in range(51)],
    }
    with pytest.raises(fg.ForgeSpecError, match="calibration_count"):
        fg.parse_spec(raw)


def test_dry_run_bundle_is_clean_relative_and_loadable(tmp_path: Path):
    raw = _raw_spec()
    out = tmp_path / "bundle"
    report = fg.forge(raw, out_dir=out, dry_run=True)
    assert report["status"] == "passed"
    assert report["dry_run"] is True
    assert report["neutral_false_fires"] == 0
    assert report["mounted_ppl"]["drift_pct"] == 0.0
    assert report["neutral_counts"] == {"calibration": 50, "heldout": 500}

    assert (out / "README.md").read_text().startswith("---\n")
    assert (out / "bundle_manifest.json").is_file()
    assert (out / "eval" / "forge_report.json").is_file()
    assert not list(out.rglob("*h_pre_slot0*"))

    manifest = json.loads((out / "bundle_manifest.json").read_text())
    assert manifest["files"]["sensors"]["cad_intent"] == "sensors/cad_intent.pt"
    assert manifest["files"]["writers"]["cad_executive"] == "writers/cad_executive"
    assert manifest["dry_run"] is True

    sensor = SpanSensorBuild.load(out / "sensors" / "cad_intent.pt")
    assert sensor.active_labels == ("l_bracket",)
    writer = load_nmod(out / "writers" / "cad_executive")
    assert writer.module_id == "org.onb.cad_executive"


def test_forge_cli_main_dry_run(tmp_path: Path):
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        "name: demo\n"
        "base_model: Qwen/Qwen2.5-0.5B-Instruct\n"
        "sensors:\n"
        "  - name: cad_intent\n"
        "    classes:\n"
        "      l_bracket:\n"
        "        - 'Make an [SPAN]L bracket[/SPAN] please'\n"
        "      NONE:\n"
        "        - 'Tell me about rust'\n"
        "    negative_labels: [NONE]\n"
        "writers:\n"
        "  - name: cad_executive\n"
        "    steps: 36\n"
        "    examples:\n"
        "      - text: 'Draft the final [SPAN]answer[/SPAN] now'\n"
        "        target: ok\n",
        encoding="utf-8",
    )
    out = tmp_path / "bundle"
    rc = fg.main([str(spec_path), "--out", str(out), "--dry-run"])
    assert rc == 0
    assert (out / "eval" / "forge_report.json").is_file()


def _teacher_spec():
    raw = _raw_spec()
    raw["sensors"] = [
        {
            "name": "cad_intent",
            "classes": {
                "l_bracket": [
                    "Make an [SPAN]L bracket[/SPAN] seed one",
                    "Create [SPAN]l_bracket[/SPAN] seed two",
                    "Build [SPAN]l_bracket[/SPAN] seed three",
                ],
                "NONE": ["Neutral seed one", "Neutral seed two", "Neutral seed three"],
            },
            "negative_labels": ["NONE"],
        }
    ]
    return raw


def test_teacher_expansion_requires_three_seeds_and_validates_output():
    raw = _teacher_spec()
    spec = fg.parse_spec(raw)
    calls = []

    def client(url, payload, headers):
        calls.append(payload)
        body = json.loads(payload["messages"][1]["content"])
        label = body["label"]
        rows = []
        for i in range(40):
            text = (
                f"Paraphrase {label} number {i} [SPAN]l_bracket[/SPAN]"
                if body["is_active"]
                else f"Paraphrase neutral {label} number {i}"
            )
            rows.append({"text": text, "label": label})
        return json.dumps(rows)

    expanded = fg.expand_with_teacher(
        spec, "http://teacher.invalid/v1", client=client, count=40
    )
    assert len(calls) == 2
    assert all(len(s.examples) == 80 for s in expanded.sensors)

    raw_bad = _teacher_spec()
    raw_bad["sensors"][0]["classes"]["l_bracket"] = (
        raw_bad["sensors"][0]["classes"]["l_bracket"][:1]
    )
    with pytest.raises(fg.ForgeSpecError, match="at least 3 seed"):
        fg.expand_with_teacher(
            fg.parse_spec(raw_bad), "http://teacher.invalid/v1",
            client=client, count=40,
        )

def test_teacher_invalid_output_aborts_without_partial_bundle(tmp_path: Path):
    spec = fg.parse_spec(_teacher_spec())

    def bad_client(url, payload, headers):
        return "not json"

    out = tmp_path / "bundle"
    with pytest.raises(fg.ForgeSpecError):
        fg.forge(spec, out_dir=out, teacher="http://teacher.invalid/v1",
                 teacher_client=bad_client, teacher_count=40)
    assert not out.exists()
