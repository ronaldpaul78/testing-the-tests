"""Paquete de replicación: copia solo lo permitido y rechaza datos privados o no distribuibles."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from paper.scripts.build_replication_package import build


def _write(root: Path, rel: str, text: str = "x = 1\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _clean_tree(root: Path) -> None:
    _write(root, "gold_quant_bot/a.py")
    _write(root, "tests/test_a.py", 'ACC = "101-004-1234567-001"  # cuenta ficticia permitida\n')
    _write(root, "gold_quant_bot/config/.env.example", "OANDA_API_TOKEN=\nPAPER_TRADING=true\n")
    _write(root, "pyproject.toml", "[project]\nname = 'x'\n")


def test_clean_tree_is_copied_with_manifest(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _clean_tree(root)
    _write(root, "data_store/XAU.parquet", "datos")
    _write(root, "experiments/holdout/SEAL.json", "{}")
    out = tmp_path / "pkg"
    copied, findings = build(root, out)
    assert findings == []
    assert "data_store/XAU.parquet" not in copied
    assert not any("holdout" in c for c in copied)
    manifest = (out / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest


def test_rebuild_keeps_published_git_history(tmp_path: Path) -> None:
    """Regenerar el paquete borra los archivos viejos pero nunca el `.git` publicado."""
    root = tmp_path / "repo"
    _clean_tree(root)
    out = tmp_path / "pkg"
    build(root, out)
    git_object = out / ".git" / "objects" / "00" / "abc"
    _write(out, ".git/objects/00/abc", "objeto")
    git_object.chmod(0o444)  # git deja sus objetos de solo lectura
    _write(out, "obsoleto.py")
    copied, findings = build(root, out)
    assert findings == []
    assert git_object.read_text(encoding="utf-8") == "objeto"
    assert not (out / "obsoleto.py").exists()
    assert not any(c.startswith(".git/") for c in copied)


def test_agents_note_is_prepended_and_original_kept(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _clean_tree(root)
    _write(root, "AGENTS.md", "# Reglas\n\nTexto original.\n")
    out = tmp_path / "pkg"
    _, findings = build(root, out)
    assert findings == []
    text = (out / "AGENTS.md").read_text(encoding="utf-8")
    assert text.startswith("> **Nota del paquete de replicación:**")
    assert text.endswith("# Reglas\n\nTexto original.\n")
    manifest = (out / "MANIFEST.sha256").read_text(encoding="utf-8")
    assert hashlib.sha256((out / "AGENTS.md").read_bytes()).hexdigest() in manifest


@pytest.mark.parametrize(
    ("rel", "text", "label"),
    [
        # Las cadenas se arman por partes para que este archivo no contenga los patrones.
        (
            "gold_quant_bot/b.py",
            'P = r"C:' + "\\\\Users" + '\\\\alguien\\\\datos"\n',
            "ruta de Windows",
        ),
        ("gold_quant_bot/b.py", 'P = "/ho' + 'me/alguien/datos/"\n', "ruta de usuario Unix"),
        ("paper/n.md", "contacto: persona" + "@" + "example.com\n", "correo"),
        ("gold_quant_bot/b.py", 'K = "AIza' + "a" * 35 + '"\n', "clave de Google"),
        ("tests/t.py", 'ACC = "101-004-' + '9999999-001"\n', "cuenta OANDA"),
        ("gold_quant_bot/config/.env.example", "OANDA_API_TOKEN=abc123\n", "campo secreto"),
        ("experiments/x.parquet", "datos", "no distribuible"),
        ("gold_quant_bot/.env", "TOKEN=x\n", "secretos"),
    ],
)
def test_forbidden_content_is_reported(tmp_path: Path, rel: str, text: str, label: str) -> None:
    root = tmp_path / "repo"
    _clean_tree(root)
    _write(root, rel, text)
    _, findings = build(root, tmp_path / "pkg")
    assert any(label in f for f in findings), findings
