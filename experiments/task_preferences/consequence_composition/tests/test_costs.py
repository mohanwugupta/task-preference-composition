from ..costs import price


def test_conservative_reservation_does_not_assume_cache():
    result = price(1_000_000, 1_000_000, output_tokens=10, requests=1000)
    assert result["expected_uncached_usd"] == 0.1 + 0.0005 * 4
    assert result["conservative_reserved_usd"] == 0.35 + 0.005


def test_combined_maximum_includes_primary_completion_cap():
    from ..semantic_costs import combined_estimate

    p = dict(proxy_input_tokens=1000000, requests=1000, expected_uncached_usd=0.102)
    a = {
        "semantic": dict(
            expected_uncached_proxy_usd=1.0, maximum_output_uncached_proxy_usd=2.0
        )
    }
    result = combined_estimate(p, a)
    assert abs(result["combined_max_output_uncached_proxy_usd"] - 2.105) < 1e-9
    assert (
        result["combined_max_output_uncached_proxy_usd"]
        > result["combined_expected_proxy_usd"]
    )
