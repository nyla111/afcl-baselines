"""Build a self-contained SPECIAL notebook with no credentials or training data."""

import json
import sys
from pathlib import Path

from reproduction.ca2fl.build_ca2fl_notebook import cell


def build():
    source = (Path(__file__).parent / "special_pacs.py").read_text(encoding="utf8")
    compile(source, "special_pacs.py", "exec")
    code = f"""
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as work:
    path=Path(work)/"special_pacs.py"
    path.write_text({source!r})
    subprocess.run([sys.executable,"-u",str(path)],check=True)
"""
    return dict(
        nbformat=4,
        nbformat_minor=4,
        metadata={
            "kernelspec": dict(
                name="python3", language="python", display_name="Python 3"
            )
        },
        cells=[
            cell(
                "markdown",
                "# SPECIAL on PACS\nIndependent reconstruction of Xu and Li, ICML 2026. Three seeds and 30 rounds per domain. Data from Li et al. via flwrlabs/pacs. A stratified split, initialization, preprocessing and batch normalization policy are assumptions. No standardized benchmark scores.",
            ),
            cell("code", code),
        ],
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf8") as f:
        json.dump(build(), f)
