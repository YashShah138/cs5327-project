# Stress report - HB_NORTH 2026-09-21

Schedule: HE17 50 MW, HE18 50 MW, HE19 15 MW, HE20 15 MW (limit $50,000)

## VaR blind spots
- Historical VaR95 $3,713.12, CVaR95 $5,116.34
- Monte Carlo (bootstrap + Pareto jumps, p_jump=0.0278) VaR95 $3,719.24, CVaR95 $5,156.17 (x1.002 historical)

## Static data window
- Spring window 2026-03-02..2026-05-30: VaR95 $2,254.78
- Summer window 2026-06-23..2026-09-20: VaR95 $3,713.12
- 9/90 summer days lost more than the spring VaR; worst summer day loss $6,406.86

## Black-swan shocks
| Shock | P&L | Loss / hist VaR | Breaches limit |
|---|---:|---:|---|
| rt_at_cap_5000 | $644,624.23 | - | False |
| da_premium_collapse_2000_to_50 | $-253,500.00 | 68.27x | True |
| worst_2026_spread_per_hour_combined | $-33,075.11 | 8.91x | False |

## VaR exceptions (Apr-Nov 2026, this schedule held every day)
- 13 exceptions in 242 days (rate 0.0537, expected 0.05)
