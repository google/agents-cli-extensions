# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The publish override: A2A everywhere the built-in can register it."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "template" / "scripts" / "publish.py"


def _load():
    spec = importlib.util.spec_from_file_location("lc_publish", str(_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.mark.parametrize(
    "layout",
    [
        (".agents-cli/manifest.yaml", ".agents-cli/deployment_metadata.json"),
        ("agents-cli-manifest.yaml", "deployment_metadata.json"),
    ],
    ids=["v2-dotdir", "v1-legacy"],
)
@pytest.mark.parametrize(
    "targets,refused",
    [
        (("agent_runtime", None), True),
        (("cloud_run", None), False),
        (("gke", None), False),
        (("cloud_run", "agent_runtime"), True),
    ],
)
def test_only_agent_runtime_is_refused(
    monkeypatch, tmp_path, capsys, layout, targets, refused
):
    manifest_rel, metadata_rel = layout
    target, deployed_target = targets
    manifest_path = tmp_path / manifest_rel
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        f"create_params:\n  deployment_target: {target}\n", encoding="utf-8"
    )
    if deployed_target:
        metadata_path = tmp_path / metadata_rel
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps({"deployment_target": deployed_target}), encoding="utf-8"
        )
    monkeypatch.chdir(tmp_path)
    mod = _load()
    calls: list[dict] = []
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda argv, env: (
            calls.append({"argv": argv, "env": env}) or type("R", (), {"returncode": 0})()
        ),
    )
    monkeypatch.setattr(mod.sys, "argv", ["publish.py", "--registration-type", "a2a"])

    code = mod.main()

    if refused:
        assert code == 2 and not calls
        assert "not supported" in capsys.readouterr().err
    else:
        # Anything the built-in can register over A2A runs the built-in, and it
        # must not re-enter the override.
        assert code == 0
        assert calls[0]["argv"][:3] == ["agents-cli", "publish", "gemini-enterprise"]
        assert calls[0]["argv"][3:] == ["--registration-type", "a2a"]
        assert calls[0]["env"]["AGENTS_CLI_DISABLE_OVERRIDES"] == "1"


@pytest.mark.parametrize(
    "manifest,metadata",
    [
        (None, None),
        ("create_params:\n", None),
        ("- not a mapping\n", "[]"),
    ],
    ids=["missing-files", "empty-create-params", "non-mapping-manifest-and-metadata"],
)
def test_missing_or_malformed_config_does_not_crash(
    monkeypatch, tmp_path, manifest, metadata
):
    if manifest is not None:
        p = tmp_path / ".agents-cli/manifest.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(manifest, encoding="utf-8")
    if metadata is not None:
        m = tmp_path / ".agents-cli/deployment_metadata.json"
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(metadata, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    mod = _load()
    monkeypatch.setattr(
        mod.subprocess, "run", lambda argv, env: type("R", (), {"returncode": 0})()
    )
    monkeypatch.setattr(mod.sys, "argv", ["publish.py"])

    assert mod.main() == 0


def test_dotdir_config_takes_precedence_over_legacy_root_files(monkeypatch, tmp_path):
    (tmp_path / "agents-cli-manifest.yaml").write_text(
        "create_params:\n  deployment_target: agent_runtime\n", encoding="utf-8"
    )
    (tmp_path / "deployment_metadata.json").write_text(
        json.dumps({"deployment_target": "agent_runtime"}), encoding="utf-8"
    )
    dotdir = tmp_path / ".agents-cli"
    dotdir.mkdir()
    (dotdir / "manifest.yaml").write_text(
        "create_params:\n  deployment_target: cloud_run\n", encoding="utf-8"
    )
    (dotdir / "deployment_metadata.json").write_text(
        json.dumps({"deployment_target": "cloud_run"}), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    mod = _load()
    calls: list[list[str]] = []
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda argv, env: calls.append(argv) or type("R", (), {"returncode": 0})(),
    )
    monkeypatch.setattr(mod.sys, "argv", ["publish.py"])

    assert mod.main() == 0
    assert calls == [["agents-cli", "publish", "gemini-enterprise"]]


def test_metadata_alone_refuses_agent_runtime_without_manifest(
    monkeypatch, tmp_path, capsys
):
    metadata = tmp_path / ".agents-cli/deployment_metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps({"deployment_target": "agent_runtime"}), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    mod = _load()
    monkeypatch.setattr(mod.sys, "argv", ["publish.py"])

    assert mod.main() == 2
    assert "not supported" in capsys.readouterr().err
