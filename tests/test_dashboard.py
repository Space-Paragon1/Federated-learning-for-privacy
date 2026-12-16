"""The static dashboard: inlined data and a JavaScript port of the accountant."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from fedpriv.privacy.accountant import compute_epsilon
from fedpriv.viz.dashboard import TEMPLATE, build

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "experiment_results.json"


@pytest.fixture(scope="module")
def results():
    return json.loads(RESULTS.read_text())


def test_committed_dashboard_matches_results(results, tmp_path):
    fresh = build(results, tmp_path / "index.html").read_text()
    assert "/*__DATA__*/" not in fresh
    assert (ROOT / "docs" / "index.html").read_text() == fresh, (
        "docs/index.html is stale: run `python -m fedpriv.viz.dashboard`")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_javascript_accountant_matches_python():
    page = TEMPLATE.read_text()
    js = page[page.index("// <accountant>"):page.index("// </accountant>")]
    cases = [(0.5, 1.1, 30, 1e-5), (0.5, 3.38, 30, 1e-5), (0.05, 0.8, 200, 1e-6),
             (1.0, 2.0, 10, 1e-5), (0.25, 11.27, 1, 1e-7)]
    script = js + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(" \
                  "c => computeEpsilon(c[0], c[1], c[2], c[3]))));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    for (q, s, t, d), eps_js in zip(cases, json.loads(out.stdout)):
        assert eps_js == pytest.approx(compute_epsilon(q, s, t, d), rel=1e-9)
