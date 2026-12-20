"""Unit tests for Polish & EU mathematical checksum PII validators."""

from app.core.polish_recognizers import (
    is_valid_nip,
    is_valid_pesel,
    is_valid_polish_id_card,
    is_valid_polish_nrb_or_iban,
    is_valid_regon,
)


def test_pesel_validation() -> None:
    assert is_valid_pesel("44051401458") is True
    assert is_valid_pesel("02270803624") is True  # 2000s encoded month (27 -> July 2002)
    assert is_valid_pesel("44051401459") is False  # Bad checksum
    assert is_valid_pesel("99133201451") is False  # Invalid month/day
    assert is_valid_pesel("1234567890") is False   # Too short


def test_nip_validation() -> None:
    assert is_valid_nip("123-456-32-18") is True
    assert is_valid_nip("PL1234563218") is True
    assert is_valid_nip("5261040828") is True
    assert is_valid_nip("123-456-32-19") is False
    assert is_valid_nip("0000000000") is False


def test_regon_validation() -> None:
    assert is_valid_regon("123456785") is True
    assert is_valid_regon("12345678512347") is True
    assert is_valid_regon("123456786") is False
    assert is_valid_regon("000000000") is False


def test_polish_id_card_validation() -> None:
    # Construct valid ID card: ABA 300000 -> verify checksum logic
    # A=10, B=11, A=10; weights [7,3,1, 9,7,3,1,7,3]
    # 10*7 + 11*3 + 10*1 = 113; check digit c at weight 9: (113 + 9*c) % 10 == 0 -> c=3 (113+27=140)
    assert is_valid_polish_id_card("ABA 300000") is True
    assert is_valid_polish_id_card("ABA300000") is True
    assert is_valid_polish_id_card("ABA 400000") is False
    assert is_valid_polish_id_card("AB 123456") is False


def test_polish_nrb_and_iban_validation() -> None:
    # Valid Polish IBAN (MOD-97 == 1)
    assert is_valid_polish_nrb_or_iban("PL61 1090 1014 0000 0712 1981 2874") is True
    assert is_valid_polish_nrb_or_iban("61 1090 1014 0000 0712 1981 2874") is True
    assert is_valid_polish_nrb_or_iban("PL62 1090 1014 0000 0712 1981 2874") is False
