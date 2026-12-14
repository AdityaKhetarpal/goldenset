from goldenset.graders import grade

NUM = {"answer": "12345.67", "answer_type": "number", "tolerance": {"rel": 0.0, "abs": 0.011}}
REL = {"answer": "100000", "answer_type": "number", "tolerance": {"rel": 0.005, "abs": 0.5}}
LAB = {"answer": "FRAUD_REPORT", "answer_type": "label", "labels": ["CARD_BLOCK", "FRAUD_REPORT", "UPI_FAILED"]}
DATE = {"answer": "2025-03-09", "answer_type": "date"}


def test_number_formats():
    assert grade(NUM, "so...\nAnswer: 12345.67")["correct"]
    assert grade(NUM, "Answer: ₹12,345.67")["correct"]
    assert grade(NUM, "Answer: Rs. 12,345.67 only")["correct"]
    assert not grade(NUM, "Answer: 12345.7")["correct"]
    r = grade(NUM, "the total is 12,345.67")
    assert r["correct"] and not r["format_ok"]


def test_relative_tolerance():
    assert grade(REL, "Answer: 100400")["correct"]
    assert not grade(REL, "Answer: 100600")["correct"]


def test_last_answer_line_wins():
    assert grade(NUM, "Answer: 1\nwait, recompute\nAnswer: 12345.67")["correct"]


def test_labels():
    assert grade(LAB, "Answer: FRAUD_REPORT")["correct"]
    assert not grade(LAB, "Answer: CARD_BLOCK")["correct"]
    # no answer line and two labels named: refuse to guess
    assert not grade(LAB, "could be CARD_BLOCK or FRAUD_REPORT")["correct"]
    assert grade(LAB, "This is FRAUD_REPORT.")["correct"]


def test_dates():
    assert grade(DATE, "Answer: 2025-03-09")["correct"]
    assert not grade(DATE, "Answer: 09-03-2025")["correct"]
