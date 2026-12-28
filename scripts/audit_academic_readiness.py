"""Automated academic readiness and reproducibility audit script.

Runs four audit suites before publishing a release:
1. ML Code Completeness Checklist (Papers With Code / NeurIPS).
2. Citation File Format (CFF 1.2.0) validation via `cffconvert` and version match.
3. Bibliographic integrity (`references.bib` <-> `main.tex`) and Crossref DOI check.
4. Engineering quality checks (`make test`, `make typecheck`, `make lint`).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
import tomllib
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _normalize_text(value: str) -> str:
    """Normalize text for accent-insensitive comparison."""
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _extract_first_author_surname(author_field: str) -> str:
    """Extract the surname of the first author from a BibTeX author field."""
    first_author = author_field.split(" and ", maxsplit=1)[0].strip()
    if "," in first_author:
        surname = first_author.split(",", maxsplit=1)[0].strip()
    else:
        parts = first_author.split()
        surname = parts[-1] if parts else ""
    return _normalize_text(re.sub(r"[{}]", "", surname))


def _parse_bib_entries(bib_text: str) -> dict[str, dict[str, str]]:
    """Parse BibTeX entries into a mapping of key -> {field: value}."""
    entries: dict[str, dict[str, str]] = {}
    entry_pattern = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
    matches = list(entry_pattern.finditer(bib_text))

    for idx, match in enumerate(matches):
        key = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(bib_text)
        body = bib_text[start:end]

        fields: dict[str, str] = {}
        for field_match in re.finditer(
            r"\b([a-zA-Z]+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)",
            body,
        ):
            name = field_match.group(1).lower()
            raw_val = field_match.group(2).strip()
            if (raw_val.startswith("{") and raw_val.endswith("}")) or (
                raw_val.startswith('"') and raw_val.endswith('"')
            ):
                raw_val = raw_val[1:-1]
            fields[name] = raw_val.strip()
        entries[key] = fields
    return entries


def _print_result(passed: bool, label: str, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    return passed


def audit_1_ml_completeness() -> list[bool]:
    print("\n=== Auditoría 1: Estándar ML Code Completeness Checklist ===")
    results: list[bool] = []

    required_files = [
        "pyproject.toml",
        "uv.lock",
        "experiments/run_taiwan_credit_benchmark.py",
        "experiments/run_model_family_comparison.py",
        "docs/FRAMEWORK_SPEC.md",
        "docs/CASE_STUDY_01_SPEC.md",
        "data/processed/summary_metrics.json",
        "data/processed/batches_30_results.csv",
        "data/processed/abc_10seeds_results.csv",
        "data/processed/model_family_abc_results.csv",
        "data/processed/redundancy_matrix.csv",
        "paper/figures/fig1_h1_ncs_vs_degradation.pdf",
        "paper/figures/fig1_h1_ncs_vs_degradation.png",
        "paper/figures/fig2_h2_abc_comparison.pdf",
        "paper/figures/fig2_h2_abc_comparison.png",
        "paper/figures/fig3_h3_monte_carlo_stability.pdf",
        "paper/figures/fig3_h3_monte_carlo_stability.png",
    ]

    for rel_path in required_files:
        path = ROOT / rel_path
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        ok = exists and size > 0
        detail = f"{size:,} bytes" if exists else "archivo no encontrado"
        results.append(_print_result(ok, rel_path, detail))

    placeholder_targets = ["paper/main.tex", "CITATION.cff", "LICENSE", "README.md"]
    placeholders = ["<YOUR_", "[ESCRIBE AQUÍ"]
    for rel_path in placeholder_targets:
        path = ROOT / rel_path
        if not path.is_file():
            results.append(
                _print_result(False, f"Sin placeholders en {rel_path}", "no encontrado")
            )
            continue
        content = path.read_text(encoding="utf-8")
        found = [p for p in placeholders if p in content]
        ok = len(found) == 0
        detail = "limpio" if ok else f"encontrado(s): {', '.join(found)}"
        results.append(_print_result(ok, f"Sin placeholders en {rel_path}", detail))

    return results


def audit_2_citation_validity() -> list[bool]:
    print("\n=== Auditoría 2: Validez Oficial de Citación (cffconvert) ===")
    results: list[bool] = []

    cff_path = ROOT / "CITATION.cff"
    if not cff_path.is_file():
        results.append(_print_result(False, "CITATION.cff", "archivo no encontrado"))
        return results

    try:
        proc = subprocess.run(
            ["uvx", "cffconvert", "--validate", "--infile", str(cff_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        ok = proc.returncode == 0
        out = (proc.stdout or proc.stderr).strip().splitlines()
        detail = out[-1] if out else f"exit code {proc.returncode}"
        results.append(_print_result(ok, "uvx cffconvert --validate", detail))
    except FileNotFoundError:
        results.append(
            _print_result(False, "uvx cffconvert --validate", "uvx no encontrado")
        )
    except subprocess.TimeoutExpired:
        results.append(
            _print_result(False, "uvx cffconvert --validate", "timeout (120s)")
        )

    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject_data = tomllib.loads(pyproject_text)
    pyproject_version = str(
        pyproject_data.get("project", {}).get("version", "")
    ).strip()

    cff_text = cff_path.read_text(encoding="utf-8")
    version_match = re.search(
        r'^version:\s*["\']?([^"\'\r\n]+)["\']?\s*$', cff_text, re.MULTILINE
    )
    cff_version = version_match.group(1).strip() if version_match else ""

    match_ok = bool(
        pyproject_version and cff_version and pyproject_version == cff_version
    )
    detail = f"CITATION.cff={cff_version!r} vs pyproject.toml={pyproject_version!r}"
    results.append(_print_result(match_ok, "Coincidencia de versión", detail))

    return results


def _verify_doi_crossref(
    doi: str, expected_year: str, expected_surname: str
) -> tuple[bool, str]:
    encoded = urllib.parse.quote(doi, safe="")
    url = f"https://api.crossref.org/works/{encoded}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "NormativeDataAnalyticsAudit/1.0 (mailto:research@example.com)"
            ),
            "Accept": "application/json",
        },
    )
    payload: dict[str, Any] | None = None
    last_error = ""
    for attempt in range(3):
        if attempt > 0:
            time.sleep(1.5 * attempt)
        else:
            time.sleep(0.5)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    last_error = f"HTTP {status}"
                    continue
                payload = json.loads(resp.read().decode("utf-8"))
                break
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code == 429 and attempt < 2:
                continue
            return False, last_error
        except Exception as exc:  # noqa: BLE001
            return False, f"error de red: {exc}"
    if payload is None:
        return False, last_error or "sin respuesta de Crossref"

    message = payload.get("message", {})
    authors = message.get("author", [])
    cr_surname = ""
    if authors:
        cr_surname = _normalize_text(str(authors[0].get("family", "")))

    cr_years: set[str] = set()
    for date_key in ("published-print", "published-online", "issued", "created"):
        parts = message.get(date_key, {}).get("date-parts", [])
        if parts and parts[0]:
            cr_years.add(str(parts[0][0]))

    year_ok = (not expected_year) or (expected_year in cr_years)
    author_ok = (not expected_surname) or (
        expected_surname in cr_surname or cr_surname in expected_surname
    )
    if year_ok and author_ok:
        return True, f"HTTP 200, autor={cr_surname}, año={sorted(cr_years)}"
    return (
        False,
        f"HTTP 200, discrepancia (esperado: {expected_surname}/{expected_year}; "
        f"Crossref: {cr_surname}/{sorted(cr_years)})",
    )


def audit_3_bibliography_crossref() -> list[bool]:
    print("\n=== Auditoría 3: Integridad Bibliográfica y Crossref ===")
    results: list[bool] = []

    tex_path = ROOT / "paper" / "main.tex"
    bib_path = ROOT / "paper" / "references.bib"
    tex_text = tex_path.read_text(encoding="utf-8")
    bib_text = bib_path.read_text(encoding="utf-8")

    cited_keys: set[str] = set()
    for match in re.finditer(r"\\cite[pt]\*?\{([^}]+)\}", tex_text):
        for raw_key in match.group(1).split(","):
            key = raw_key.strip()
            if key:
                cited_keys.add(key)

    entries = _parse_bib_entries(bib_text)
    bib_keys = set(entries.keys())

    missing = sorted(cited_keys - bib_keys)
    orphans = sorted(bib_keys - cited_keys)
    bijection_ok = len(missing) == 0 and len(orphans) == 0
    detail = (
        f"citadas={len(cited_keys)}, bib={len(bib_keys)}, "
        f"faltantes={missing}, huérfanas={orphans}"
    )
    results.append(
        _print_result(bijection_ok, "Biyección main.tex <-> references.bib", detail)
    )

    for key, fields in sorted(entries.items()):
        doi = fields.get("doi", "").strip()
        if not doi:
            continue
        expected_year = fields.get("year", "").strip()
        expected_surname = _extract_first_author_surname(fields.get("author", ""))
        ok, info = _verify_doi_crossref(doi, expected_year, expected_surname)
        results.append(_print_result(ok, f"Crossref DOI [{key}] ({doi})", info))

    return results


def audit_4_engineering_quality() -> list[bool]:
    print("\n=== Auditoría 4: Calidad de Ingeniería ===")
    results: list[bool] = []

    has_make = shutil.which("make") is not None
    targets = [
        ("make test", ["make", "test"], ["uv", "run", "pytest"]),
        ("make typecheck", ["make", "typecheck"], ["uv", "run", "mypy"]),
        ("make lint", ["make", "lint"], ["uv", "run", "ruff", "check", "."]),
    ]

    for label, make_cmd, fallback_cmd in targets:
        cmd = make_cmd if has_make else fallback_cmd
        try:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=300,
            )
            ok = proc.returncode == 0
            detail = f"exit code {proc.returncode}"
            if not has_make:
                detail += " (vía fallback, make no está en PATH)"
            results.append(_print_result(ok, label, detail))
        except Exception as exc:  # noqa: BLE001
            results.append(_print_result(False, label, str(exc)))

    return results


def main() -> int:
    print("Iniciando auditoría integral de legitimidad y reproducibilidad académica...")
    all_results: list[bool] = []
    all_results.extend(audit_1_ml_completeness())
    all_results.extend(audit_2_citation_validity())
    all_results.extend(audit_3_bibliography_crossref())
    all_results.extend(audit_4_engineering_quality())

    passed = sum(1 for r in all_results if r)
    total = len(all_results)
    failed = total - passed

    print("\n=== Resumen Final ===")
    print(f"Total: {passed}/{total} PASS, {failed} FAIL")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
