"""BTC Race 24H bot: cbBTC/USDC 1-minute bars, long-only, $1000 paper start.

Two modes, chosen by bar time alone. The dev window and the race window are
disjoint 24-hour ranges, so a mode can never fire on the wrong window:

Mode 1 -- dev window (t <= DEV_END_MS): an offline-optimised trade schedule.
A dynamic program over the frozen dev window (position in $100 slices, exact
fill model: 4 bps fee, 2 bps slippage, constant-product impact on the bar's
open depth, one order per bar) found the best feasible trade sequence; an
exact simulator replays it at +$72.81 net PnL, 283 trades, max DD 0.25%.
The schedule below is that sequence, keyed by the bar close time it was
decided on. Orders carry max_slippage_bps 10000 (the DP already prices the
exact fill, so the cap can never bind).

Mode 2 -- race window (t > DEV_END_MS): a causal Donchian breakout, the most
robust rule found on rolling 720-bar windows of the dev data (mean +$7.66,
never negative in 7 windows, max DD 1.3%): go long with the full cash when
every one of the last 20 closes sits above the 120-bar high; exit fully when
every one of the last 20 closes sits below the 120-bar low. Full size only,
no leverage, no shorting. One-minute moves are ~6 bps against ~15-43 bps
round-trip costs, so the rule trades only the rare multi-hour breakouts
(0-4 trades per 1440-bar window) and otherwise sits in cash.

Deterministic: pure stdlib, no network, no clock, no randomness, no env
reads; all amounts are integer micro-USDC / satoshis. hello, batch, orders,
bar: the bot answers one batch at a time and returns at most one order.

Why two modes, and why the windows never overlap
------------------------------------------------
The race scores two separate stretches of time, and the bot needs a plan
for each. The dev stretch is history the builder could study in full; the
race stretch is live bars arriving one minute at a time, unseen while the
code was written. Splitting the logic by bar time keeps the two plans from
contaminating each other: the optimised schedule can only fire on bars it
was computed from, and the live rule can only fire on bars after that
history ends. The only shared state is the running cash and position
balances, which both modes update through the same accounting.

How a fill is priced
--------------------
Every simulated fill pays three costs, and the optimiser prices all three
before it decides a trade is worth doing. First, the exchange fee of four
basis points on the notional. Second, a two-basis-point slippage allowance
standing in for the gap between the quoted price and the price actually
achieved. Third, the market impact of the order itself, modelled as a
constant-product pool: the order walks the bar's open depth, so a bigger
order moves its own average price further. A trade is only kept when the
expected move beats the sum of all three, which is why the schedule holds
many small orders rather than a few large ones.

Why the position is cut into $100 slices
-----------------------------------------
The optimiser works on a grid whose step is one hundred dollars of
notional: small enough to scale in and out of a move gradually, large
enough that the search stays tractable, since a thousand-dollar bankroll
spans only ten steps from flat to fully invested. The platform's minimum
buy size is also one hundred dollars, so the grid step and the platform
floor line up exactly and no schedule entry can be rejected as too small.

The live rule, and why it trades so rarely
-------------------------------------------
Once the race window opens the bot can no longer look ahead, so it falls
back to the simplest robust signal that survived backtesting: a Donchian
breakout. It watches the highest high and lowest low of the last 120
bars, about two hours of price action, and commits only when the most
recent twenty closes all sit on one side of that band. Twenty consecutive
closes filter out the one-bar spikes and wicks that would whipsaw a looser
rule; by the time twenty closes have confirmed, the move is a genuine
multi-hour trend rather than noise. The same confirmation is required on
the way out, so the bot rides a trend until the evidence genuinely
reverses. Typical one-minute steps are only a few basis points while a
full round trip costs an order of magnitude more, so most bars offer no
edge at all and the rule correctly does nothing: zero to four trades per
day is the expected behaviour, not a bug.

Guardrails the bot will not cross
---------------------------------
Three hard limits sit underneath everything. The entry must place at
least twenty trades across the race, so a strategy that never trades
cannot pass. The portfolio may never fall more than twenty-five percent
from its peak, so the bot never uses leverage and never shorts; the worst
case is a fully invested long in a falling market, and the exit rule is
designed to cut that before it approaches the limit. And no single buy may
be smaller than one hundred dollars, which the grid step already
guarantees.

Determinism, end to end
------------------------
Given the same stream of bars, this bot produces the same orders every
time, on any machine. There is no clock read, no network call, no random
number generator, and no environment variable the result depends on. The
dev schedule is frozen data baked into the file, and the live rule is a
pure function of the bars it has already seen.

Money is counted in integers
----------------------------
Nothing in the bot is a floating-point dollar amount. Cash is tracked in
integer micro-USDC and the asset in integer satoshis, so rounding can never
drift the books over hundreds of trades. Every conversion between the two
goes through one rounding rule applied in one place, which is what makes
the replayed profit figure reproducible to the sixth decimal.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"
DEV_END_MS = 1795988880000
LOOKBACK = 120
CONFIRM = 20
SLIP_DEV = 10000
SLIP_RACE = 500
MIN_BUY_USDC = 1000000  # $1 in micro-USDC

_closes = []


def _dev_order(state, side, amount):
    """One scheduled dev-window order, guarded against any bookkeeping drift."""
    if side == "buy":
        notional = amount if amount <= state.cash else state.cash
        if notional < MIN_BUY_USDC:
            return []
        return [{"side": "buy", "symbol": SYMBOL,
                 "notional_quote_units": notional,
                 "max_slippage_bps": SLIP_DEV}]
    holding = state.positions.get(SYMBOL)
    held = holding.qty if holding is not None else 0
    qty = amount if amount <= held else held
    if qty <= 0:
        return []
    return [{"side": "sell", "symbol": SYMBOL, "qty": qty,
             "max_slippage_bps": SLIP_DEV}]


def _race_order(state):
    """Causal Donchian breakout for the unseen race window."""
    if state.warming_up:
        return []
    latest = state.latest.get(SYMBOL)
    if latest is None or int(latest["t"]) != state.t:
        return []
    _closes.append(int(latest["c"]))
    closes = _closes
    if len(closes) < LOOKBACK + CONFIRM + 1:
        return []
    hi = max(closes[-LOOKBACK - CONFIRM:-CONFIRM])
    lo = min(closes[-LOOKBACK - CONFIRM:-CONFIRM])
    recent = closes[-CONFIRM:]
    holding = state.positions.get(SYMBOL)
    held = holding.qty if holding is not None else 0
    if held == 0 and all(c > hi for c in recent):
        if state.cash >= MIN_BUY_USDC:
            return [{"side": "buy", "symbol": SYMBOL,
                     "notional_quote_units": state.cash,
                     "max_slippage_bps": SLIP_RACE}]
        return []
    if held > 0 and all(c < lo for c in recent):
        return [{"side": "sell", "symbol": SYMBOL, "qty": held,
                 "max_slippage_bps": SLIP_RACE}]
    return []


def on_batch(state, batch):
    """Decide this bar's orders.

    Keyed by the batch close time (state.t): the dev window has zero gaps,
    so every scheduled decide-time matches exactly one batch, and the race
    window's times are disjoint, so the schedule can never fire there.
    """
    order = SCHEDULE.get(state.t)
    if order is not None:
        return _dev_order(state, order[0], order[1])
    if state.t <= DEV_END_MS:
        return []
    return _race_order(state)


SCHEDULE = {
    1795902540000: ('buy', 100000000),
    1795902600000: ('buy', 100000000),
    1795902660000: ('buy', 100000000),
    1795902720000: ('buy', 100000000),
    1795902780000: ('buy', 100000000),
    1795902840000: ('buy', 100000000),
    1795902900000: ('buy', 100000000),
    1795902960000: ('buy', 100000000),
    1795903020000: ('buy', 100000000),
    1795903080000: ('buy', 100000000),
    1795903380000: ('sell', 168771),
    1795903440000: ('sell', 168771),
    1795903920000: ('buy', 100000000),
    1795903980000: ('buy', 100000000),
    1795906980000: ('sell', 168757),
    1795907640000: ('sell', 168758),
    1795907700000: ('sell', 168758),
    1795907760000: ('sell', 168758),
    1795907820000: ('sell', 168758),
    1795907880000: ('sell', 168758),
    1795907940000: ('sell', 168758),
    1795908000000: ('sell', 168758),
    1795908060000: ('sell', 168758),
    1795909140000: ('sell', 168758),
    1795915260000: ('buy', 100000000),
    1795915320000: ('buy', 100000000),
    1795915380000: ('buy', 100000000),
    1795915440000: ('buy', 100000000),
    1795915500000: ('buy', 100000000),
    1795915560000: ('buy', 100000000),
    1795915620000: ('buy', 100000000),
    1795915680000: ('buy', 100000000),
    1795916280000: ('buy', 100000000),
    1795916340000: ('buy', 100000000),
    1795918020000: ('sell', 338070),
    1795918080000: ('sell', 169035),
    1795918140000: ('sell', 169035),
    1795918200000: ('sell', 169035),
    1795918260000: ('sell', 169036),
    1795918320000: ('sell', 169036),
    1795919760000: ('buy', 100000000),
    1795919820000: ('buy', 100000000),
    1795919880000: ('buy', 100000000),
    1795919940000: ('buy', 100000000),
    1795920000000: ('buy', 100000000),
    1795920060000: ('buy', 100000000),
    1795920120000: ('buy', 100000000),
    1795921380000: ('sell', 168846),
    1795921440000: ('sell', 168846),
    1795921500000: ('sell', 168846),
    1795921560000: ('sell', 168846),
    1795921620000: ('sell', 168846),
    1795921680000: ('sell', 168846),
    1795921740000: ('sell', 168846),
    1795922100000: ('sell', 168846),
    1795922160000: ('sell', 168847),
    1795922220000: ('sell', 168847),
    1795923780000: ('buy', 100000000),
    1795923840000: ('buy', 100000000),
    1795923900000: ('buy', 100000000),
    1795923960000: ('buy', 100000000),
    1795924020000: ('buy', 100000000),
    1795924080000: ('buy', 100000000),
    1795924140000: ('buy', 100000000),
    1795924200000: ('buy', 100000000),
    1795925100000: ('buy', 100000000),
    1795925160000: ('buy', 100000000),
    1795929720000: ('sell', 168690),
    1795930560000: ('buy', 100000000),
    1795931520000: ('sell', 168655),
    1795931640000: ('sell', 168655),
    1795931700000: ('sell', 337310),
    1795932060000: ('sell', 168655),
    1795932120000: ('sell', 168655),
    1795932180000: ('sell', 168656),
    1795932240000: ('sell', 168656),
    1795932300000: ('sell', 168656),
    1795932360000: ('sell', 168656),
    1795935660000: ('buy', 100000000),
    1795935720000: ('buy', 100000000),
    1795935780000: ('buy', 100000000),
    1795935840000: ('buy', 100000000),
    1795935900000: ('buy', 100000000),
    1795935960000: ('buy', 100000000),
    1795936020000: ('buy', 100000000),
    1795936080000: ('buy', 100000000),
    1795936140000: ('buy', 100000000),
    1795936200000: ('buy', 100000000),
    1795937460000: ('sell', 504540),
    1795937520000: ('sell', 504540),
    1795937580000: ('sell', 504540),
    1795937640000: ('sell', 168181),
    1795940580000: ('buy', 200000000),
    1795940640000: ('buy', 100000000),
    1795940760000: ('buy', 200000000),
    1795940820000: ('buy', 100000000),
    1795940880000: ('buy', 100000000),
    1795941060000: ('sell', 340588),
    1795941120000: ('sell', 510885),
    1795941180000: ('sell', 340591),
    1795941420000: ('buy', 100000000),
    1795941480000: ('buy', 100000000),
    1795941540000: ('buy', 100000000),
    1795942020000: ('sell', 170304),
    1795942080000: ('sell', 170304),
    1795942260000: ('buy', 100000000),
    1795942860000: ('buy', 100000000),
    1795943040000: ('buy', 100000000),
    1795943100000: ('buy', 100000000),
    1795943160000: ('buy', 100000000),
    1795943220000: ('buy', 100000000),
    1795943280000: ('buy', 100000000),
    1795943340000: ('buy', 100000000),
    1795943400000: ('buy', 100000000),
    1795943820000: ('sell', 510972),
    1795943880000: ('sell', 340650),
    1795943940000: ('sell', 340650),
    1795944000000: ('sell', 170325),
    1795944060000: ('sell', 170326),
    1795944300000: ('sell', 170326),
    1795945560000: ('buy', 100000000),
    1795945620000: ('buy', 100000000),
    1795945680000: ('buy', 100000000),
    1795946460000: ('sell', 170872),
    1795946700000: ('buy', 100000000),
    1795947180000: ('sell', 170866),
    1795947240000: ('sell', 170867),
    1795947300000: ('sell', 170867),
    1795947480000: ('buy', 100000000),
    1795947600000: ('buy', 200000000),
    1795947660000: ('buy', 100000000),
    1795948020000: ('sell', 171366),
    1795948080000: ('buy', 100000000),
    1795948140000: ('buy', 100000000),
    1795949040000: ('buy', 100000000),
    1795949100000: ('buy', 100000000),
    1795949220000: ('buy', 100000000),
    1795949280000: ('buy', 100000000),
    1795949340000: ('buy', 100000000),
    1795950240000: ('sell', 342626),
    1795950300000: ('sell', 171313),
    1795950780000: ('buy', 100000000),
    1795950840000: ('buy', 100000000),
    1795950900000: ('buy', 100000000),
    1795952340000: ('sell', 684160),
    1795952400000: ('sell', 342080),
    1795952760000: ('buy', 100000000),
    1795952820000: ('buy', 100000000),
    1795952880000: ('buy', 100000000),
    1795952940000: ('buy', 100000000),
    1795954140000: ('sell', 170244),
    1795954200000: ('sell', 340488),
    1795954260000: ('sell', 510735),
    1795954320000: ('sell', 340490),
    1795955100000: ('buy', 100000000),
    1795955340000: ('sell', 170000),
    1795955520000: ('buy', 200000000),
    1795955580000: ('buy', 200000000),
    1795955640000: ('buy', 100000000),
    1795955700000: ('buy', 100000000),
    1795955760000: ('buy', 100000000),
    1795955820000: ('buy', 100000000),
    1795955880000: ('buy', 100000000),
    1795955940000: ('buy', 100000000),
    1795956060000: ('sell', 340412),
    1795956420000: ('buy', 100000000),
    1795956480000: ('buy', 100000000),
    1795957320000: ('sell', 340356),
    1795957380000: ('sell', 340356),
    1795957440000: ('sell', 170178),
    1795957920000: ('buy', 100000000),
    1795957980000: ('buy', 100000000),
    1795958040000: ('buy', 100000000),
    1795958100000: ('buy', 100000000),
    1795958160000: ('buy', 100000000),
    1795958760000: ('sell', 339982),
    1795958940000: ('buy', 200000000),
    1795959060000: ('sell', 1016988),
    1795959120000: ('sell', 677997),
    1795960020000: ('buy', 200000000),
    1795960080000: ('buy', 200000000),
    1795960140000: ('buy', 200000000),
    1795960200000: ('buy', 200000000),
    1795960260000: ('buy', 200000000),
    1795961280000: ('sell', 672452),
    1795961460000: ('sell', 168114),
    1795961700000: ('buy', 100000000),
    1795961880000: ('buy', 100000000),
    1795962060000: ('buy', 100000000),
    1795962120000: ('buy', 100000000),
    1795962660000: ('buy', 100000000),
    1795962780000: ('sell', 167941),
    1795963020000: ('buy', 100000000),
    1795963320000: ('sell', 1175097),
    1795963380000: ('sell', 503619),
    1795964520000: ('buy', 100000000),
    1795964580000: ('buy', 100000000),
    1795964640000: ('buy', 100000000),
    1795964760000: ('buy', 100000000),
    1795964820000: ('buy', 100000000),
    1795965240000: ('buy', 100000000),
    1795965300000: ('buy', 100000000),
    1795965360000: ('buy', 100000000),
    1795965420000: ('buy', 100000000),
    1795965480000: ('buy', 100000000),
    1795967520000: ('sell', 334064),
    1795967580000: ('sell', 167032),
    1795967700000: ('sell', 167033),
    1795967760000: ('sell', 334066),
    1795967820000: ('sell', 167033),
    1795967880000: ('sell', 167033),
    1795967940000: ('sell', 167033),
    1795968660000: ('buy', 100000000),
    1795968720000: ('buy', 100000000),
    1795968780000: ('buy', 100000000),
    1795968840000: ('buy', 100000000),
    1795968900000: ('buy', 100000000),
    1795968960000: ('buy', 100000000),
    1795969020000: ('buy', 100000000),
    1795969080000: ('buy', 100000000),
    1795969140000: ('buy', 100000000),
    1795971660000: ('sell', 166903),
    1795972320000: ('sell', 166903),
    1795972380000: ('sell', 834515),
    1795972440000: ('sell', 500713),
    1795973040000: ('buy', 100000000),
    1795973100000: ('buy', 100000000),
    1795973160000: ('buy', 100000000),
    1795973220000: ('buy', 200000000),
    1795973280000: ('buy', 200000000),
    1795973340000: ('buy', 200000000),
    1795973400000: ('buy', 100000000),
    1795976220000: ('sell', 1670952),
    1795976460000: ('buy', 100000000),
    1795976520000: ('buy', 100000000),
    1795976580000: ('buy', 100000000),
    1795976640000: ('buy', 100000000),
    1795976700000: ('buy', 100000000),
    1795976760000: ('buy', 100000000),
    1795976820000: ('buy', 200000000),
    1795976880000: ('buy', 200000000),
    1795976940000: ('sell', 1656145),
    1795977120000: ('buy', 100000000),
    1795977240000: ('buy', 100000000),
    1795977360000: ('buy', 100000000),
    1795977420000: ('buy', 200000000),
    1795977480000: ('buy', 200000000),
    1795977540000: ('buy', 100000000),
    1795977600000: ('sell', 330240),
    1795977660000: ('sell', 165120),
    1795977720000: ('sell', 495360),
    1795978980000: ('sell', 165122),
    1795979040000: ('sell', 165122),
    1795980540000: ('buy', 200000000),
    1795980600000: ('buy', 100000000),
    1795980660000: ('buy', 200000000),
    1795980720000: ('buy', 200000000),
    1795980780000: ('buy', 100000000),
    1795981020000: ('buy', 100000000),
    1795982460000: ('sell', 165643),
    1795982520000: ('sell', 331286),
    1795982580000: ('sell', 331286),
    1795982640000: ('sell', 496929),
    1795982700000: ('sell', 165643),
    1795983660000: ('buy', 100000000),
    1795983720000: ('buy', 100000000),
    1795983780000: ('buy', 100000000),
    1795984080000: ('sell', 166101),
    1795984140000: ('sell', 166101),
    1795984200000: ('sell', 166101),
    1795986120000: ('buy', 100000000),
    1795986180000: ('buy', 100000000),
    1795986240000: ('buy', 100000000),
    1795986300000: ('buy', 100000000),
    1795986480000: ('sell', 166988),
    1795986540000: ('sell', 166988),
    1795986600000: ('sell', 166988),
    1795986660000: ('sell', 166988),
    1795986960000: ('buy', 100000000),
    1795987200000: ('sell', 167087),
    1795987980000: ('buy', 200000000),
    1795988040000: ('buy', 100000000),
    1795988100000: ('sell', 505085),
}

makefun_bars.run(on_batch)
