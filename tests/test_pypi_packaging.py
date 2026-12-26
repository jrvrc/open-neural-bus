"""Static release-readiness checks for pyproject.toml, README, and publish workflow."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_release_metadata_and_optional_dependency_boundaries():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "open-neural-bus"
    assert project["version"] == "1.2.0"
    assert project["license"] == "Apache-2.0"
    assert "LICENSE" in project.get("license-files", [])
    assert project["requires-python"] == ">=3.10"
    assert project["readme"] == "README.md"
    assert len(project["classifiers"]) >= 4
    assert any(c.startswith("Programming Language :: Python :: 3") for c in project["classifiers"])
    assert project["urls"]["Homepage"] == "https://github.com/jrvrc/open-neural-bus"
    assert project["urls"]["Repository"] == "https://github.com/jrvrc/open-neural-bus"
    assert project["urls"]["Issues"].endswith("/issues")

    core = [dep.lower() for dep in project["dependencies"]]
    assert core, "base distribution must declare its lightweight deps"
    for forbidden in ("vllm", "torch", "xgrammar", "cryptography"):
        assert not any(dep.startswith(forbidden) or forbidden in dep.split("[")[0] for dep in core)
    extras = project["optional-dependencies"]
    assert any(dep.lower().startswith("vllm") for dep in extras["vllm"])
    assert any(dep.lower().startswith("torch") for dep in extras["torch"])

    eps = project["entry-points"]
    assert eps["vllm.general_plugins"]["onb"] == (
        "onb.vllm_plugin.model_plugin:register_onb_models"
    )
    assert eps["vllm.logits_processors"]["onb"] == (
        "onb.vllm_plugin.logits_processor:ONBLogitsProcessor"
    )
    assert "open_neural_bus" in data["tool"]["setuptools"]["py-modules"]
    import open_neural_bus
    import onb

    assert open_neural_bus.__version__ == onb.__version__


def test_readme_has_no_relative_pypi_broken_links():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    relative = []
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        relative.append(target)
    assert relative == []
    # Images that render inline on PyPI must be absolute raw/CDN URLs.
    for image_target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        assert image_target.startswith(
            ("https://raw.githubusercontent.com/", "https://huggingface.co/")
        )


def test_publish_workflow_uses_trusted_publishing_and_is_gated():
    wf_path = REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml"
    assert wf_path.is_file()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    on_block = wf.get("on", wf.get(True))
    assert "release" in on_block and "published" in on_block["release"]["types"]
    dispatch = on_block["workflow_dispatch"]["inputs"]["target"]
    assert dispatch["default"] == "testpypi"
    assert dispatch["options"] == ["testpypi", "pypi"]
    jobs = wf["jobs"]
    for job_name in ("publish-testpypi", "publish-pypi"):
        job = jobs[job_name]
        assert job["permissions"]["id-token"] == "write"
        uses = [step.get("uses", "") for step in job["steps"]]
        assert any(u.startswith("pypa/gh-action-pypi-publish@release/v1") for u in uses)
    assert "build" in jobs
