from pathlib import Path
import pandas as pd


def test_bbc_schema_contract(tmp_path: Path):
    """The raw data contract used by the validation DVC gate."""
    csv = tmp_path / "bbc.csv"
    pd.DataFrame({"category": ["sport"], "text": ["A valid article"]}).to_csv(csv, index=False)
    loaded = pd.read_csv(csv)
    assert set(loaded.columns) == {"category", "text"}
    assert loaded.text.str.strip().ne("").all()
    assert set(loaded.category) <= {"business", "entertainment", "politics", "sport", "tech"}
