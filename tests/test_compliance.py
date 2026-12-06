"""T-71: compliance checklist and generated model license list."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import check_licenses as cl
from avb.booth.ui import STRINGS
from avb.config import AppConfig

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "COMPLIANCE.md"


def _models() -> list[dict]:
    return cl.load_manifest(ROOT / "models" / "manifest.toml")


def test_models_markdown_lists_every_entry() -> None:
    models = _models()
    md = cl.models_markdown(models)
    for m in models:
        row = next(line for line in md.splitlines() if line.startswith(f"| {m['id']} |"))
        assert m["license"] in row and m["file"] in row
        assert ("已核准" if m["approved"] else "未核准") in row
    assert f"共 {len(models)} 項" in md


def test_unapproved_and_pipes_are_rendered_safely() -> None:
    md = cl.models_markdown(
        [{"id": "x", "file": "a/b.bin", "license": "A | B", "approved": False, "notes": "n"}]
    )
    row = md.splitlines()[2]
    assert "未核准" in row and "A \\| B" in row
    assert row.count(" | ") == 5  # 6 columns, the license pipe is escaped


def test_embed_is_idempotent_and_requires_markers() -> None:
    text = f"intro\n{cl.MODELS_BEGIN}\nold\n{cl.MODELS_END}\noutro\n"
    once = cl.embed(text, "TABLE")
    assert once == cl.embed(once, "TABLE")
    assert "old" not in once and "intro" in once and "outro" in once
    with pytest.raises(ValueError):
        cl.embed("no markers", "TABLE")


def test_out_of_date_doc_fails_the_check(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    doc = tmp_path / "docs" / "COMPLIANCE.md"
    shutil.copy(DOC, doc)
    models = _models()
    assert cl.check_compliance_doc(tmp_path, models) == []
    models.append(dict(models[0], id="new-model"))  # manifest changed, doc not regenerated
    errors = cl.check_compliance_doc(tmp_path, models)
    assert errors and "--embed" in errors[0]
    doc.write_text("markers removed", encoding="utf-8")
    assert "markers" in cl.check_compliance_doc(tmp_path, models)[0]


def test_embed_cli_writes_doc(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "models").mkdir()
    shutil.copy(ROOT / "models" / "manifest.toml", tmp_path / "models" / "manifest.toml")
    doc = tmp_path / "docs" / "COMPLIANCE.md"
    doc.write_text(f"# x\n{cl.MODELS_BEGIN}\n{cl.MODELS_END}\n", encoding="utf-8")
    policy = str(ROOT / "tools" / "license_policy.toml")
    assert cl.main(["--root", str(tmp_path), "--policy", policy, "--embed"]) in (0, 1)
    assert cl.check_compliance_doc(tmp_path, _models()) == []
    assert "nsfw-vit-int8" in doc.read_text(encoding="utf-8")


def test_real_doc_is_in_sync_and_complete() -> None:
    assert cl.check_compliance_doc(ROOT, _models()) == []
    text = DOC.read_text(encoding="utf-8")
    for heading in ("影像怎麼處理", "告知與同意文字範本", "品牌與肖像檢查清單", "模型授權清單"):
        assert heading in text
    hours = f"{AppConfig().photo.retention_hours:g}"
    for lang in ("zh-TW", "en"):
        s = STRINGS[lang]
        for text_ in (
            s["consent_title"],
            s["consent_body"].format(hours=hours),
            s["share_scan"].format(hours=hours),
            s["share_display_only"],
        ):
            assert text_ in text, (lang, text_)
    assert f"{hours} 小時" in text  # retention period stated
