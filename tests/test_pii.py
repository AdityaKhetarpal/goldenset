"""Hand-written cases the generator never produced: the held-out check on the scrubber."""
import random

import pytest

from goldenset.pii import fake_aadhaar, fake_card, luhn_valid, scrub, verhoeff_valid


@pytest.mark.parametrize("text,expected", [
    ("Call me on 9876543210 please", "Call me on [PHONE] please"),
    ("my no. is +91 98765 43210.", "my no. is [PHONE]."),
    ("write to priya.sharma@gmail.com", "write to [EMAIL]"),
    ("paid to rahul@okhdfcbank yesterday", "paid to [UPI] yesterday"),
    ("PAN: ABCPK1234Q", "PAN: [PAN]"),
    ("IFSC HDFC0001234", "IFSC [IFSC]"),
    ("my account number is 50100234567891", "my account number is [ACCOUNT]"),
    ("Regards,\nNeha Kulkarni", "Regards,\n[NAME]"),
])
def test_catches_pii(text, expected):
    assert scrub(text)[0] == expected


@pytest.mark.parametrize("text", [
    "Rs 1,23,456.50 debited on 05-03-2026",
    "₹9876543210 is not a phone number when it is money",
    "UTR 412345678901 for your reference",
    "Order ID: 4031234567890",
    "Call our toll-free 1800-123-4567",
    "Dear Sir/Madam, my card ending 4321 was declined",
    "Txn of INR 7,500.00 at BIGBASKET on 12/11/2025",
])
def test_leaves_non_pii_alone(text):
    assert scrub(text)[0] == text


def test_aadhaar_and_card_checksums():
    rng = random.Random(1)
    for _ in range(200):
        a = fake_aadhaar(rng).replace(" ", "")
        c = fake_card(rng).replace(" ", "")
        assert verhoeff_valid(a) and len(a) == 12
        assert luhn_valid(c) and len(c) == 16
        assert scrub(f"aadhaar {a}")[0] == "aadhaar [AADHAAR]"
        assert scrub(f"card {c}")[0] == "card [CARD]"


def test_twelve_digits_failing_verhoeff_are_kept():
    rng = random.Random(2)
    kept = 0
    for _ in range(200):
        n = str(rng.randint(2 * 10**11, 10**12 - 1))
        if not verhoeff_valid(n) and not (n.startswith("91") and n[2] in "6789"):  # 91XXXXXXXXXX is a phone
            assert scrub(f"number {n} here")[0] == f"number {n} here"
            kept += 1
    assert kept > 150
