"""Check the frozen primary metrics and provide a literal-code secondary diagnostic."""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from panel import digest, raw_json, score


def literal_code_score(row, prediction):
    """Read the first nonblank nonfence line; preserve inline comment markers."""
    first = next((line.strip() for line in prediction.splitlines()
                  if line.strip() and not line.lstrip().startswith("```")), "")
    return float(any(first == reference.strip() for reference in row["answers"]))


def main():
    panel = (BASE / "panel.jsonl").read_text(encoding="utf8")
    inputs = [json.loads(line) for line in panel.splitlines()]
    primary = defaultdict(list)
    misses = []
    code_literal = []
    for row in inputs:
        reference = row["answers"][0]
        prediction = json.dumps(reference) if row["task"] == "extraction" else reference
        result = score(row, prediction)["score"]
        primary[row["task"]].append(result)
        if row["task"] == "lcc":
            literal = literal_code_score(row, prediction)
            code_literal.append(literal)
            if result < 1:
                misses.append(dict(id=row["id"], dataset=row["metadata"]["dataset"],
                                   reference=reference, official=result, literal=literal))
    raw_json(HERE / "scorer_checks.json", dict(
        panel_sha256=digest(panel),
        reference_as_prediction={task:dict(n=len(values), mean=sum(values)/len(values),
                                  within_1e_7_of_one=sum(abs(v-1)<1e-7 for v in values))
                                 for task,values in primary.items()},
        code_literal_line_matches=sum(code_literal), code_official_misses=misses,
        interpretation="The official code scorer skips any line containing //, #, or a backtick, including a quoted URL. The primary score is frozen. Literal first-line comparison is a secondary text-only diagnostic."))
if __name__ == "__main__":
    main()
