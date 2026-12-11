"""A chain no fitter can use must say why, not only that it failed."""
import numpy as np
import pandas as pd
import pytest

from rnd.bootstrap import total_uncertainty
from rnd.chain import OptionChain


def test_failure_names_each_fitter_and_its_reason():
    K = np.array([95.0, 100.0, 105.0])
    nan = np.full(3, np.nan)
    chain = OptionChain(strikes=K, call_bid=nan, call_ask=nan, put_bid=nan, put_ask=nan, T=0.02,
                        expiry=pd.Timestamp("2026-12-18 16:00", tz="America/New_York"))
    with pytest.raises(RuntimeError) as e:
        total_uncertainty(chain, n_boot=2)
    msg = str(e.value)
    assert msg.startswith("no smile fitter succeeded (") and "svi: " in msg and "spline: " in msg
