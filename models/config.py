MARKET_HYPERPARAMS = {
    "snp500": {
        "rank_w": 0.04,
        "causal_w": 10,
        "treatment_w": 0.05,
        "orth_w": 20,
        "treatment_threshold": 0.5
    },
    "nikkei": {
        "rank_w": 0.12,
        "causal_w": 0.08,
        "treatment_w": 0.05,
        "orth_w": 5,
        "treatment_threshold": 0.5
    },
    "csi500": {
        "rank_w": 0.04,
        "causal_w": 0.08,
        "treatment_w": 0.1,
        "orth_w": 20,
        "treatment_threshold": 0.5
    }
}


def get_market_hyperparams(market_name):
    key = str(market_name).lower()
    return MARKET_HYPERPARAMS.get(key, MARKET_HYPERPARAMS["snp500"])
