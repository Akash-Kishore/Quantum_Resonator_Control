# Frozen cross-probe OFAT contrast footnotes

- `C-1` (`rl__dither__plain` and `rl__rabi__plain`). The primary endpoint uses 34 Rabi, 34 dither and 40 Ramsey OFAT cells. Cross-probe aggregates use probe-specific OFAT cells, including different omega and tau sweeps and a Ramsey T2 sweep.
- `C-2` (`rl__ramsey_iq__plain` and `rl__dither__plain`). The primary endpoint uses 34 Rabi, 34 dither and 40 Ramsey OFAT cells. Cross-probe aggregates use probe-specific OFAT cells, including different omega and tau sweeps and a Ramsey T2 sweep.
- `C-7` (`rl__dither__DRcurr` and `rl__dither__plain`) and `C-8` (`rl__dither__DRcurr` and `rl__dither__DR`). Corrected on 23 December 2026 from a post-hoc re-evaluation, because the original DR and DRcurr evaluations used randomized conditions. See [T1_Z1_CORRECTION.md](T1_Z1_CORRECTION.md).
- `C-5` (`rl__dither__filter` and `rl__dither__plain`). Only the Holm multiplier and adjusted p-value changed, as a result of the C-7 correction.
