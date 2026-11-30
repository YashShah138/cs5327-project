# Stress report - HB_NORTH 2026-09-21

Schedule: HE17 50 MW, HE18 50 MW, HE19 50 MW, HE20 50 MW (limit $50,000)

## VaR blind spots
- Historical VaR95 $7,014.64, CVaR95 $9,944.15
- Monte Carlo (bootstrap + Pareto jumps, p_jump=0.0278) VaR95 $7,950.25, CVaR95 $9,968.31 (x1.133 historical)

## Static data window
- Spring window 2026-03-02..2026-05-30: VaR95 $4,708.87
- Summer window 2026-06-23..2026-09-20: VaR95 $7,014.64
- 10/90 summer days lost more than the spring VaR; worst summer day loss $12,302.87

## Black-swan shocks
| Shock | P&L | Loss / hist VaR | Breaches limit |
|---|---:|---:|---|
| rt_at_cap_5000 | $990,467.02 | - | False |
| da_premium_collapse_2000_to_50 | $-390,000.00 | 55.6x | True |
| worst_2026_spread_per_hour_combined | $-47,995.87 | 6.84x | False |

## VaR exceptions (Apr-Nov 2026, this schedule held every day)
- 17 exceptions in 242 days (rate 0.0702, expected 0.05)
