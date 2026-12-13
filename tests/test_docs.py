"""The README's claims match the code and the reports."""

import json
import re
import subprocess

import pytest

from conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "artifacts" / "model_meta.json").read_text(encoding="utf-8"))

# README model names -> keys of reports/metrics.json test.all_models
MODELS = {
    "Logistic regression (baseline)": "A: logistic regression",
    "WoE scorecard (chosen, calibrated)": "B: WoE scorecard (chosen, calibrated)",
    "XGBoost, original notebook settings": "XGBoost, legacy settings",
    "XGBoost, tuned": "XGBoost, tuned",
}
COLUMNS = {"ROC-AUC": "roc_auc", "Gini": "gini", "KS": "ks", "PR-AUC": "pr_auc", "Brier": "brier"}


def section(title: str) -> str:
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", README, re.S | re.M)
    assert match, f"README has no '{title}' section"
    return match.group(1)


def results_table() -> dict[str, dict[str, str]]:
    lines = [ln for ln in section("Results").splitlines() if ln.startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = {}
    for line in lines[2:]:
        cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
        if cells[0] in MODELS:
            rows[cells[0]] = dict(zip(header[1:], cells[1:], strict=True))
    return rows


def test_results_table_lists_every_model():
    assert set(results_table()) == set(MODELS)
    assert set(MODELS.values()) == set(METRICS["test"]["all_models"])


@pytest.mark.parametrize("model", list(MODELS))
def test_results_numbers_match_metrics_json(model):
    shown = results_table()[model]
    actual = METRICS["test"]["all_models"][MODELS[model]]
    for column, key in COLUMNS.items():
        assert shown[column] == f"{actual[key]:.4f}", (model, column)


def test_decision_numbers_match_metrics_json():
    chosen = METRICS["test"]["chosen"]
    results = section("Results")
    assert f"t\\* = {METRICS['threshold_pd']:g}" in results
    assert f"{chosen['approval_rate']:.2%}" in results
    assert f"{chosen['approved_default_rate']:.2%}" in results
    assert f"+{chosen['profit_vs_approve_all'] / 1e6:.2f}M" in results
    assert f"{chosen['pr_auc_baseline']:.4f}" in results
    assert f"model version `{METRICS['model_version']}`" in results


def test_version_and_scale_quoted_in_the_readme_are_current():
    assert META["model_version"] in section("API")
    assert f"every {META['score_scaling']['pdo']:g} points" in section("How it works")
    assert f"t\\* = {META['decision']['threshold_pd']:g}" in section("How it works")


def linked_paths(text: str) -> list[str]:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # placeholders in comments are not links
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    return [t for t in targets if not t.startswith(("http://", "https://", "#", "mailto:"))]


@pytest.mark.parametrize("document", ["README.md", "MODEL_CARD.md"])
def test_every_relative_link_exists(document):
    text = (ROOT / document).read_text(encoding="utf-8")
    for target in linked_paths(text):
        assert (ROOT / target).exists(), f"{document} links to missing {target}"


def test_license_exists_and_matches_the_badge():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "license-MIT" in README


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return out.splitlines()


def test_project_structure_names_only_tracked_paths():
    tree = section("Project structure")
    tracked = tracked_files()
    if not tracked:
        pytest.skip("not a git checkout")
    names = []
    for line in tree.splitlines():
        if top := re.match(r"[├└]── (.+?)(?:\s{2,}|$)", line):  # top-level entries, comma-separated
            names += [n.strip() for n in top.group(1).split(",")]
        elif nested := re.match(r"│   [├└]── (\S+)", line):  # entries of src/credit_risk/
            names.append(f"src/credit_risk/{nested.group(1)}")
    assert len(names) > 30
    for name in names:
        name = name.rstrip("/")
        assert any(f == name or f.startswith(name + "/") for f in tracked), name


def test_project_structure_covers_every_top_level_entry():
    tracked = tracked_files()
    if not tracked:
        pytest.skip("not a git checkout")
    tree = section("Project structure")
    top_level = {f.split("/")[0] for f in tracked}
    for entry in top_level:
        assert entry in tree, f"{entry} is tracked but missing from the README structure"


def test_every_package_module_is_listed():
    tree = section("Project structure")
    for module in (ROOT / "src" / "credit_risk").glob("*.py"):
        assert module.name in tree, module.name
