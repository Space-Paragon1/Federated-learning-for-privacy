"""README numbers come from the committed results file, never by hand."""
import json
from pathlib import Path

import pytest

from fedpriv.viz.tables import TABLES, load_sources, render

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "experiment_results.json"


@pytest.fixture(scope="module")
def results():
    return json.loads(RESULTS.read_text())


def test_readme_tables_match_committed_results(results):
    readme = (ROOT / "README.md").read_text()
    for name in [*TABLES, "oulad_headline", "oulad_fairness"]:
        assert f"<!-- table:{name} -->" in readme, f"README lost the {name} table"
    assert render(results, readme, load_sources(RESULTS)) == readme, (
        "README tables are stale: run `python -m fedpriv.viz.tables`")


def test_prefixed_table_reads_its_own_source(results):
    other = {**results, "fairness": {"rows": []}}
    text = "<!-- table:alt_fairness -->\n<!-- /table:alt_fairness -->"
    out = render(results, text, {"alt": other})
    assert "| Setting |" in out and "FedAvg" not in out


def test_render_touches_only_marked_blocks(results):
    text = "intro\n<!-- table:audit -->\nold\n<!-- /table:audit -->\noutro | not a table |\n"
    out = render(results, text)
    assert out.startswith("intro\n") and out.endswith("outro | not a table |\n")
    assert "old" not in out and "| Accountant ε |" in out
    assert render(results, out) == out


def test_unknown_table_is_an_error(results):
    with pytest.raises(KeyError):
        render(results, "<!-- table:nope -->\n<!-- /table:nope -->")
