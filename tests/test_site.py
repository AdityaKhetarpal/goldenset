"""The published page must stay fast: one self-contained file, with the heavy data loaded only when needed."""
import gzip
import json
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"


def test_first_view_needs_one_request():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<link rel="stylesheet"' not in page
    assert "<script src" not in page
    data = re.search(r'<script type="application/json" id="site-data">(.*?)</script>', page, re.S)
    assert json.loads(data.group(1))["models"]
    assert len(gzip.compress(page.encode())) < 20_000


def test_question_list_leaves_out_replies_and_every_reply_is_reachable():
    questions = json.loads((WEB / "data" / "questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 500
    for q in questions:
        assert "m" not in q
        replies = json.loads((WEB / "data" / "replies" / f"{q['t']}-{q['d']}.json").read_text(encoding="utf-8"))
        assert set(replies[q["id"]]) == set(q["ok"])
