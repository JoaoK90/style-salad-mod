"""Append-only CSV tables of results (one row per evaluation or epoch)."""
import csv
from pathlib import Path


def append_row(path, row):
    """Append ``row`` (a dict) to the CSV at ``path``; a new file gets the header first.

    An existing file must have exactly the same columns, so rows can never be misaligned.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as handle:
            if next(csv.reader(handle), None) != list(row):
                raise ValueError(f"{path} has other columns; write to another CSV file (csv_name).")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return path
