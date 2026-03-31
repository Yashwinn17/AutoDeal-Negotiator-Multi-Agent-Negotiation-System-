"""
test_tools.py — Unit tests for AutoDeal pricing tools
Run: python -m pytest tests/
"""
import sys
sys.path.insert(0, ".")

from src.tools import (
    calculate_monthly_payment, calculate_dealer_margin,
    get_floor_price, evaluate_offer_fairness, get_finance_rate
)


def test_monthly_payment_basic():
    """$30,000 - $3,000 down = $27,000 principal at 6% for 60 months ≈ $522"""
    payment = calculate_monthly_payment(30000, 3000, 0, 6.0, 60)
    assert 510 < payment < 540, f"Expected ~$522, got ${payment}"


def test_monthly_payment_zero_rate():
    payment = calculate_monthly_payment(24000, 0, 0, 0.0, 48)
    assert payment == 500.0


def test_monthly_payment_with_trade():
    no_trade = calculate_monthly_payment(30000, 3000, 0, 5.0, 60)
    with_trade = calculate_monthly_payment(30000, 3000, 5000, 5.0, 60)
    assert with_trade < no_trade


def test_dealer_margin():
    result = calculate_dealer_margin(35000, 31000)
    assert result["gross_profit"] == 4000
    assert abs(result["margin_pct"] - 11.43) < 0.1


def test_floor_price():
    vehicle = {"dealer_cost": 30000}
    floor = get_floor_price(vehicle, min_margin_pct=2.0)
    assert floor == 30600.0


def test_offer_fairness_buyer_wins():
    result = evaluate_offer_fairness(31000, 35000, 29000, 33000)
    assert result["buyer_score"] > result["seller_score"]


def test_offer_fairness_seller_wins():
    result = evaluate_offer_fairness(34800, 35000, 29000, 33000)
    assert result["seller_score"] > result["buyer_score"]


def test_finance_rate_excellent_credit():
    result = get_finance_rate("Toyota", 780)
    assert result["apr"] < 4.5  # Should get below-base rate
    assert result["qualified"] is True


def test_finance_rate_poor_credit():
    result = get_finance_rate("Honda", 580)
    assert result["apr"] > 8.0  # Higher rate for poor credit
    assert result["qualified"] is True  # Still qualifies


def test_finance_rate_denied():
    result = get_finance_rate("Ford", 550)
    assert result["qualified"] is False


if __name__ == "__main__":
    tests = [
        test_monthly_payment_basic,
        test_monthly_payment_zero_rate,
        test_monthly_payment_with_trade,
        test_dealer_margin,
        test_floor_price,
        test_offer_fairness_buyer_wins,
        test_offer_fairness_seller_wins,
        test_finance_rate_excellent_credit,
        test_finance_rate_poor_credit,
        test_finance_rate_denied,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  ✅ {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
