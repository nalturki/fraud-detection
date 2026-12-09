from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def clean_transaction(**overrides):
    """A low-risk domestic transaction; override one field to test a single rule."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_high_risk_device_adds_risk():
    assert score_transaction(clean_transaction(device_risk_score=85)) > score_transaction(clean_transaction())


def test_high_risk_device_scores_above_medium_risk_device():
    assert score_transaction(clean_transaction(device_risk_score=85)) > score_transaction(
        clean_transaction(device_risk_score=50)
    )


def test_international_adds_risk():
    assert score_transaction(clean_transaction(is_international=1)) > score_transaction(clean_transaction())


def test_high_velocity_adds_risk():
    assert score_transaction(clean_transaction(velocity_24h=8)) > score_transaction(clean_transaction())


def test_high_velocity_scores_above_moderate_velocity():
    assert score_transaction(clean_transaction(velocity_24h=8)) > score_transaction(
        clean_transaction(velocity_24h=4)
    )


def test_prior_chargebacks_add_risk():
    no_history = score_transaction(clean_transaction())
    one_chargeback = score_transaction(clean_transaction(prior_chargebacks=1))
    two_chargebacks = score_transaction(clean_transaction(prior_chargebacks=2))
    assert no_history < one_chargeback < two_chargebacks


def test_known_fraud_pattern_is_high_risk():
    # Profile of transaction 50011, a confirmed chargeback.
    tx = {
        "device_risk_score": 85,
        "is_international": 1,
        "amount_usd": 1400,
        "velocity_24h": 8,
        "failed_logins_24h": 7,
        "prior_chargebacks": 1,
    }
    assert label_risk(score_transaction(tx)) == "high"


def test_clean_transaction_is_low_risk():
    assert label_risk(score_transaction(clean_transaction())) == "low"


def test_label_risk_boundaries():
    # Scores exactly on a cut-off belong to the higher label.
    assert label_risk(0) == "low"
    assert label_risk(29) == "low"
    assert label_risk(30) == "medium"
    assert label_risk(59) == "medium"
    assert label_risk(60) == "high"
    assert label_risk(100) == "high"


def test_rule_thresholds_start_exactly_at_cut_off():
    base = score_transaction(clean_transaction())
    assert score_transaction(clean_transaction(device_risk_score=69)) == base + 10
    assert score_transaction(clean_transaction(device_risk_score=70)) == base + 25
    assert score_transaction(clean_transaction(amount_usd=999.99)) == base + 10
    assert score_transaction(clean_transaction(amount_usd=1000)) == base + 25
    assert score_transaction(clean_transaction(velocity_24h=5)) == base + 5
    assert score_transaction(clean_transaction(velocity_24h=6)) == base + 20
    assert score_transaction(clean_transaction(failed_logins_24h=4)) == base + 10
    assert score_transaction(clean_transaction(failed_logins_24h=5)) == base + 20


def test_failed_logins_add_risk():
    assert score_transaction(clean_transaction(failed_logins_24h=6)) > score_transaction(clean_transaction())


def test_score_is_capped_at_100():
    worst_case = {
        "device_risk_score": 99,
        "is_international": 1,
        "amount_usd": 5000,
        "velocity_24h": 20,
        "failed_logins_24h": 20,
        "prior_chargebacks": 5,
    }
    assert score_transaction(worst_case) == 100
