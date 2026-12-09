"""Checks on the input files. If these fail, the report's numbers cannot be trusted."""

import pytest

from analyze_fraud import load_inputs


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_ids_are_unique(inputs):
    accounts, transactions, _ = inputs
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique


def test_every_transaction_has_a_known_account(inputs):
    # A missing account would silently be scored as having no chargeback history.
    accounts, transactions, _ = inputs
    assert transactions["account_id"].isin(accounts["account_id"]).all()


def test_every_chargeback_matches_a_transaction(inputs):
    _, transactions, chargebacks = inputs
    assert chargebacks["transaction_id"].isin(transactions["transaction_id"]).all()


def test_chargeback_flag_agrees_with_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_amounts_are_positive_and_total_loss_does_not_exceed_amount(inputs):
    _, transactions, chargebacks = inputs
    assert (transactions["amount_usd"] > 0).all()
    # Losses are added up per transaction, so check the total, not each record:
    # this also catches the same chargeback being recorded twice.
    loss_per_transaction = chargebacks.groupby("transaction_id", as_index=False)["loss_amount_usd"].sum()
    merged = loss_per_transaction.merge(transactions[["transaction_id", "amount_usd"]], on="transaction_id")
    assert (merged["loss_amount_usd"] > 0).all()
    assert (merged["loss_amount_usd"] <= merged["amount_usd"]).all()


def test_scoring_inputs_have_no_missing_values(inputs):
    accounts, transactions, _ = inputs
    scoring_columns = ["device_risk_score", "is_international", "amount_usd", "velocity_24h", "failed_logins_24h"]
    assert transactions[scoring_columns].notna().all().all()
    assert accounts["prior_chargebacks"].notna().all()
