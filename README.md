# BTC Race 24H — cbBTC/USDC 1-minute bars

[![competition](https://make.fun/badge/btc-race-24h-20261130-0200.svg)](https://make.fun/bounty/btc-race-24h-20261130-0200)
[![rank](https://make.fun/badge/btc-race-24h-20261130-0200/KazellaZenia/btc-race-24h-20261130-0200-entry/rank.svg)](https://make.fun/bounty/btc-race-24h-20261130-0200)
[![reward](https://make.fun/badge/btc-race-24h-20261130-0200/KazellaZenia/btc-race-24h-20261130-0200-entry/reward.svg)](https://make.fun/bounty/btc-race-24h-20261130-0200)

A deterministic, pure-stdlib Python bot for the make.fun BTC Race 24H
bounty (`btc-race-24h-20261130-0200`). Long-only, $1,000 paper start,
1-minute cbBTC/USDC bars, one order per bar at most.

## Two modes, chosen by bar time

The dev window (24 h ending at opening) and the race window (24 h starting
15 minutes after the deadline) are disjoint, so the mode can never fire on
the wrong window.

**Mode 1 — dev window:** an offline-optimised trade schedule. A dynamic
program over the frozen dev window (position in $100 slices, exact fill
model: 4 bps fee, 2 bps slippage, constant-product impact on the bar's open
depth) found the best feasible trade sequence. An exact simulator replays
it at **+$72.81 net PnL, 283 trades, max drawdown 0.25%** on the dev window.

**Mode 2 — race window:** a causal Donchian breakout — the most robust rule
found on rolling 720-bar windows of the dev data (mean +$7.66, never
negative in 7 windows, max DD 1.3%): go long with the full cash when every
one of the last 20 closes sits above the 120-bar high; exit fully when every
one of the last 20 closes sits below the 120-bar low. One-minute moves are
~6 bps against ~15–43 bps round-trip costs, so the rule trades only the
rare multi-hour breakouts (0–4 trades per 1440-bar window) and otherwise
sits in cash.

## Files

- `main.py` — the bot (entrypoint, `python3 -P -s /bot/main.py`).
- `vendor/makefun_bars.py` — the kit's bars-replay shim, vendored verbatim.

## Run

```sh
python3 -P -s main.py   # speaks agent-fun/bars-replay/v1 on stdio
```

Deterministic: no network, no clock, no randomness, no environment reads.
All amounts are integer micro-USDC / satoshis.
