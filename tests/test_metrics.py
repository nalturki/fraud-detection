"""Checks that the risk summary metrics are calculated correctly.

The summary is what fraud operations and business leaders read, so each
number is checked against a small hand-worked example and against the
real input files.
"""

import pandas as pd
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results


@pytest.fixture
def small_scored():
    # Four transactions with known labels, so every metric can be worked out by hand.
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "risk_label": ["high", "high", "low", "medium"],
            "amount_usd": [100.0, 300.0, 50.0, 200.0],
        }
    )


def chargeback_file(rows):
    """Build a chargebacks table from (transaction_id, loss_amount_usd) pairs."""
    return pd.DataFrame(rows, columns=["transaction_id", "loss_amount_usd"])


def summary_row(summary, label):
    return summary.set_index("risk_label").loc[label]


# --- Hand-worked examples -------------------------------------------------


def test_summary_counts_amounts_and_rates(small_scored):
    chargebacks = chargeback_file([(1, 100.0), (3, 50.0)])
    summary = summarize_results(small_scored, chargebacks)

    high = summary_row(summary, "high")
    assert high["transactions"] == 2
    assert high["total_amount_usd"] == pytest.approx(400.0)
    assert high["avg_amount_usd"] == pytest.approx(200.0)
    assert high["chargebacks"] == 1
    assert high["chargeback_rate"] == pytest.approx(0.5)
    assert high["fraud_loss_usd"] == pytest.approx(100.0)

    low = summary_row(summary, "low")
    assert low["chargebacks"] == 1
    assert low["chargeback_rate"] == pytest.approx(1.0)
    assert low["fraud_loss_usd"] == pytest.approx(50.0)

    medium = summary_row(summary, "medium")
    assert medium["chargebacks"] == 0
    assert medium["chargeback_rate"] == pytest.approx(0.0)
    assert medium["fraud_loss_usd"] == pytest.approx(0.0)


def test_duplicate_chargeback_records_count_once(small_scored):
    # Two partial chargebacks on the same transaction are one fraud case,
    # and their losses add up.
    chargebacks = chargeback_file([(1, 60.0), (1, 40.0)])
    high = summary_row(summarize_results(small_scored, chargebacks), "high")
    assert high["chargebacks"] == 1
    assert high["chargeback_rate"] == pytest.approx(0.5)
    assert high["fraud_loss_usd"] == pytest.approx(100.0)


def test_chargebacks_for_unknown_transactions_are_ignored(small_scored):
    chargebacks = chargeback_file([(99, 500.0)])
    summary = summarize_results(small_scored, chargebacks)
    assert summary["chargebacks"].sum() == 0
    assert summary["fraud_loss_usd"].sum() == 0


def test_no_chargebacks_gives_zero_rates(small_scored):
    summary = summarize_results(small_scored, chargeback_file([]))
    assert (summary["chargebacks"] == 0).all()
    assert (summary["chargeback_rate"] == 0).all()
    assert (summary["fraud_loss_usd"] == 0).all()


def test_summary_lists_risk_levels_from_highest_to_lowest(small_scored):
    summary = summarize_results(small_scored, chargeback_file([]))
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]


def test_empty_risk_level_shows_zeros_instead_of_disappearing(small_scored):
    no_high = small_scored[small_scored["risk_label"] != "high"]
    summary = summarize_results(no_high, chargeback_file([(3, 50.0)]))

    assert summary["risk_label"].tolist() == ["high", "medium", "low"]
    high = summary_row(summary, "high")
    for column in ["transactions", "total_amount_usd", "avg_amount_usd", "chargebacks", "chargeback_rate", "fraud_loss_usd"]:
        assert high[column] == 0, column
    assert summary.notna().all().all()


# --- Real data: the summary must reconcile with the input files -----------


@pytest.fixture(scope="module")
def real_data():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    summary = summarize_results(scored, chargebacks)
    return transactions, chargebacks, scored, summary


def test_scoring_keeps_every_transaction_once(real_data):
    transactions, _, scored, _ = real_data
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique


def test_scores_and_labels_are_valid(real_data):
    _, _, scored, _ = real_data
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_summary_transaction_count_matches_input(real_data):
    transactions, _, _, summary = real_data
    assert summary["transactions"].sum() == len(transactions)


def test_summary_dollars_match_input(real_data):
    transactions, _, _, summary = real_data
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())


def test_summary_chargeback_count_matches_input(real_data):
    _, chargebacks, _, summary = real_data
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()


def test_summary_rates_are_consistent(real_data):
    _, _, _, summary = real_data
    assert summary["chargeback_rate"].between(0, 1).all()
    expected = summary["chargebacks"] / summary["transactions"]
    assert summary["chargeback_rate"].tolist() == pytest.approx(expected.tolist())


def test_summary_fraud_loss_matches_input(real_data):
    _, chargebacks, _, summary = real_data
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_average_amount_is_total_divided_by_count(real_data):
    _, _, _, summary = real_data
    expected = summary["total_amount_usd"] / summary["transactions"]
    assert summary["avg_amount_usd"].tolist() == pytest.approx(expected.tolist())


# --- Business outcome on the current data ---------------------------------


def test_all_confirmed_fraud_is_flagged_medium_or_high(real_data):
    _, chargebacks, scored, _ = real_data
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert set(fraud["risk_label"]) <= {"medium", "high"}


def test_no_legitimate_transaction_is_flagged_high(real_data):
    _, chargebacks, scored, _ = real_data
    legit = scored[~scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert (legit["risk_label"] != "high").all()


def test_flagged_levels_capture_all_fraud_losses(real_data):
    # Every dollar of confirmed fraud loss sits in a level that gets reviewed.
    _, chargebacks, _, summary = real_data
    flagged_loss = summary.loc[summary["risk_label"].isin(["high", "medium"]), "fraud_loss_usd"].sum()
    assert flagged_loss == pytest.approx(chargebacks["loss_amount_usd"].sum())
