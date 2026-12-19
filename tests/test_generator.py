import pandas as pd

from app.data.generator import generate_transactions


def test_transaction_count():
    df = generate_transactions(n_transactions=100)

    assert len(df) == 100


def test_unique_transaction_ids():
    df = generate_transactions(n_transactions=100)

    assert df["transaction_id"].is_unique


def test_valid_fraud_labels():
    df = generate_transactions(n_transactions=1000)

    assert set(df["is_fraud"].unique()) == {0, 1}


def test_nonnegative_amounts():
    df = generate_transactions(n_transactions=100)

    assert (df["amount"] >= 0).all()


def test_no_missing_values():
    df = generate_transactions(n_transactions=100)

    assert not df.isnull().any().any()


def test_reproducibility():
    first = generate_transactions(seed=42)
    second = generate_transactions(seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_independent_splits():
    train = generate_transactions(split="train")
    test = generate_transactions(split="test")

    for column in ["account_id", "device_id", "merchant_id"]:

        assert set(train[column]).isdisjoint(test[column])