"""
Snail Matching Event round simulator.

Simulates rounds of the doll-drawing minigame to compare average coin
output of different Round Abilities.

=== Rules implemented (see README.md for full clarifications) ===

Board: 8 slots, 8 possible doll colors, uniform random draw per doll.
Round starts with 13 doll packs (1 pack = 1 doll), empty board.

Each "drawing step":
  1. Draw up to min(packs_remaining, empty_slots) dolls into empty slots.
  2. Resolve Lucky Color Reward for each newly-drawn doll matching the
     lucky color (100 coins, 1 pack each; doll stays on board / not
     removed, and can also count towards matches - "double dip").
     Only NEWLY drawn dolls trigger this, not dolls already sitting on
     the board from a previous step.
  3. Resolve Drawing Rewards in priority order (highest tier first).
     For each color, greedily match from the top of the priority list
     down; matched dolls are removed from the board and cannot be
     reused for a lower-tier match of the same color (e.g. 6 dolls of
     one color = one Hexuple match, consuming all 6; not a Quad+Double).
  4. Resolve All Clear Reward if the board is completely empty after
     step 3 (can trigger multiple times per round if the board is
     cleared more than once across drawing steps).
  5. If packs remain (including bonus packs awarded this round), go to
     the next drawing step. Freed slots stay empty until then (no
     mid-step refill).
Round ends when no packs remain and no empty slot can be filled.

Drawing Rewards (priority order, highest first):
  Octuple  (8 same) : 30000 coins, 30 packs
  Family Photo (all 8 colors present on board): 1888 coins, 8 packs
    NOTE: Family Photo does not consume/remove dolls (it's a board-state
    check, not color-count match) - implemented as non-consuming.
  Septuple (7 same) : 20000 coins, 20 packs
  Hexuple  (6 same)  : 10000 coins, 10 packs   [source doc typo'd as 7; treated as 6]
  Pentuple (5 same)  : 5000 coins, 8 packs
  Quad     (4 same)  : 800 coins, 5 packs
  Triple   (3 same)  : 200 coins, 3 packs
  Double   (2 same)  : 100 coins, 1 pack

All Clear: 666 coins, 5 packs (board fully empty after drawing rewards resolve)

Round Abilities (pick exactly one per simulated round; the sim does NOT
stack multiple abilities - see NOTE below):
  none              : baseline, no ability
  triple_match      : Triple match gets +1 extra doll pack
  lucky_bag         : +2 extra packs at round start
  doll_buff         : Double match reward coins +50%
  quad_match        : Quad match gets +5 extra doll packs
  coin_buff         : +20% extra coins for the whole round (all coin rewards)
  triple_coin_buff  : Triple match reward coins +100%
  lucky_color_buff  : Lucky Color reward coins +100%
  double_coin_buff  : Double match reward coins +20%
  clear_buff        : All Clear reward gets +3 extra doll packs
  pentuple_plus     : Pentuple match or higher gets +10 extra doll packs

  (Full House ability is intentionally NOT implemented: it references a
  "Full House" reward that does not exist in the Drawing Rewards list.
  Per user decision, this ability is disregarded/omitted from the sim.)

NOTE on stacking multiple buffs: the current implementation only ever
applies ONE ability at a time, matching the objective of comparing
single-ability picks. If future work wants to test *combinations* of
abilities, percentage coin buffs should stack ADDITIVELY, i.e.
total_multiplier = 1 + sum(individual bonus fractions), applied to the
relevant reward type(s), rather than compounding multiplicatively.
This has NOT been implemented/verified - only single-ability runs are
supported today.

=== Output / persistence ===
Each run's per-round coin totals are appended to a SQLite database
(results.db) under a run_id, so subsequent invocations can pool more
samples for the same ability and/or do ad-hoc analysis / visualization
later with pandas / matplotlib against the raw per-round data.
"""

import argparse
import math
import random
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

COLORS = ["grey", "orange", "green", "blue", "purple", "yellow", "red", "white"]
NUM_SLOTS = 8
STARTING_PACKS = 13

DB_PATH = Path(__file__).parent / "results.db"

ABILITIES = [
    "none",
    "triple_match",
    "lucky_bag",
    "doll_buff",
    "quad_match",
    "coin_buff",
    "triple_coin_buff",
    "lucky_color_buff",
    "double_coin_buff",
    "clear_buff",
    "pentuple_plus",
]

# Drawing reward table, priority order (highest tier first).
# Each entry: (name, count_required, coins, packs)
DRAWING_REWARDS = [
    ("octuple", 8, 30000, 30),
    ("septuple", 7, 20000, 20),
    ("hexuple", 6, 10000, 10),
    ("pentuple", 5, 5000, 8),
    ("quad", 4, 800, 5),
    ("triple", 3, 200, 3),
    ("double", 2, 100, 1),
]

FAMILY_PHOTO_COINS = 1888
FAMILY_PHOTO_PACKS = 8

LUCKY_COLOR_COINS = 100
LUCKY_COLOR_PACKS = 1

ALL_CLEAR_COINS = 666
ALL_CLEAR_PACKS = 5


@dataclass
class RoundResult:
    coins: int
    packs_used: int
    drawing_steps: int


def simulate_round(ability: str, rng: random.Random) -> RoundResult:
    board = []  # list of colors currently on the board, len <= 8
    packs_remaining = STARTING_PACKS
    if ability == "lucky_bag":
        packs_remaining += 2

    lucky_color = rng.choice(COLORS)

    total_coins = 0.0
    drawing_steps = 0

    # global coin multiplier from Coin Buff ability (applies to all rewards)
    coin_mult = 1.2 if ability == "coin_buff" else 1.0

    first_step = True
    while True:
        empty_slots = NUM_SLOTS - len(board)
        draw_n = min(packs_remaining, empty_slots)

        if first_step:
            # Step 4 of spec: initial board state (all empty) does not
            # trigger rewards; but drawing still happens to fill it in
            # the same "drawing begins" step 5. We just proceed normally;
            # since board starts empty, there's nothing to "not reward"
            # beyond the fact draws only start now.
            first_step = False

        if draw_n <= 0:
            break

        packs_remaining -= draw_n
        drawing_steps += 1
        new_dolls = [rng.choice(COLORS) for _ in range(draw_n)]
        board.extend(new_dolls)

        # Step 6: Lucky Color Reward - only newly drawn dolls trigger it.
        lucky_hits = sum(1 for d in new_dolls if d == lucky_color)
        if lucky_hits:
            lc_coin_mult = 2.0 if ability == "lucky_color_buff" else 1.0
            total_coins += lucky_hits * LUCKY_COLOR_COINS * lc_coin_mult * coin_mult
            packs_remaining += lucky_hits * LUCKY_COLOR_PACKS

        # Step 7: Drawing Rewards, priority order, per color greedy match.
        # Family Photo (all 8 colors present) is checked against the
        # board state before matches consume dolls, and does not remove
        # any dolls (non-consuming, board-state based reward).
        if len(set(board)) == NUM_SLOTS:
            total_coins += FAMILY_PHOTO_COINS * coin_mult
            packs_remaining += FAMILY_PHOTO_PACKS

        counts = {}
        for d in board:
            counts[d] = counts.get(d, 0) + 1

        remaining_board = []
        for color in COLORS:
            n = counts.get(color, 0)
            if n == 0:
                continue
            leftover = n
            for name, req, coins, packs in DRAWING_REWARDS:
                if leftover >= req:
                    reward_coins = float(coins)
                    reward_packs = packs
                    if ability == "doll_buff" and name == "double":
                        reward_coins *= 1.5
                    if ability == "double_coin_buff" and name == "double":
                        reward_coins *= 1.2
                    if ability == "triple_coin_buff" and name == "triple":
                        reward_coins *= 2.0
                    if ability == "triple_match" and name == "triple":
                        reward_packs += 1
                    if ability == "quad_match" and name == "quad":
                        reward_packs += 5
                    if ability == "pentuple_plus" and req >= 5:
                        reward_packs += 10

                    total_coins += reward_coins * coin_mult
                    packs_remaining += reward_packs
                    leftover -= req
                    break  # only the single highest-tier match applies to this color's dolls
            if leftover > 0:
                remaining_board.extend([color] * leftover)

        board = remaining_board

        # Step 8: All Clear Reward - can trigger multiple times per round.
        if not board:
            total_coins += ALL_CLEAR_COINS * coin_mult
            extra_packs = ALL_CLEAR_PACKS
            if ability == "clear_buff":
                extra_packs += 3
            packs_remaining += extra_packs

        # Step 9/10: loop while packs remain and board has room (or is empty).
        if packs_remaining <= 0:
            break

    packs_used_total = STARTING_PACKS + (2 if ability == "lucky_bag" else 0)
    return RoundResult(coins=int(round(total_coins)), packs_used=packs_used_total, drawing_steps=drawing_steps)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            ability TEXT NOT NULL,
            created_at REAL NOT NULL,
            seed INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS round_results (
            run_id INTEGER NOT NULL,
            ability TEXT NOT NULL,
            coins INTEGER NOT NULL,
            drawing_steps INTEGER NOT NULL,
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_round_ability ON round_results(ability)")
    conn.commit()
    return conn


def run_simulation(ability: str, n_rounds: int, seed: int | None, progress_every: int = 100_000):
    rng = random.Random(seed)
    conn = init_db()
    cur = conn.execute(
        "INSERT INTO runs (ability, created_at, seed) VALUES (?, ?, ?)",
        (ability, time.time(), seed),
    )
    run_id = cur.lastrowid

    coins_list = []
    batch = []
    t0 = time.time()
    for i in range(1, n_rounds + 1):
        result = simulate_round(ability, rng)
        coins_list.append(result.coins)
        batch.append((run_id, ability, result.coins, result.drawing_steps))

        if len(batch) >= 10_000:
            conn.executemany(
                "INSERT INTO round_results (run_id, ability, coins, drawing_steps) VALUES (?, ?, ?, ?)",
                batch,
            )
            conn.commit()
            batch.clear()

        if i % progress_every == 0:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            print(f"  [{ability}] {i:,}/{n_rounds:,} rounds ({rate:,.0f} rounds/sec)", file=sys.stderr)

    if batch:
        conn.executemany(
            "INSERT INTO round_results (run_id, ability, coins, drawing_steps) VALUES (?, ?, ?, ?)",
            batch,
        )
        conn.commit()
    conn.close()
    return coins_list, run_id


def percentile(sorted_data, pct):
    if not sorted_data:
        return float("nan")
    k = (len(sorted_data) - 1) * (pct / 100)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_data[int(k)]
    d0 = sorted_data[f] * (c - k)
    d1 = sorted_data[c] * (k - f)
    return d0 + d1


def print_stats(ability: str, coins_list, pooled: bool = False):
    n = len(coins_list)
    if n == 0:
        print(f"{ability}: no data")
        return
    mean = statistics.fmean(coins_list)
    stdev = statistics.stdev(coins_list) if n > 1 else 0.0
    sorted_data = sorted(coins_list)
    label = "pooled (all runs)" if pooled else "this run"
    print(f"\n=== {ability} [{label}, n={n:,}] ===")
    print(f"  mean coins:   {mean:,.2f}")
    print(f"  std dev:      {stdev:,.2f}")
    print(f"  min / max:    {sorted_data[0]:,} / {sorted_data[-1]:,}")
    for p in [5, 25, 50, 75, 95, 99]:
        print(f"  p{p:<3}:         {percentile(sorted_data, p):,.2f}")
    # standard error of the mean, useful for judging if sample size is sufficient
    sem = stdev / math.sqrt(n) if n > 1 else float("nan")
    print(f"  SEM:          {sem:,.4f}  (95% CI: +/- {1.96*sem:,.2f})")


def load_pooled_coins(ability: str):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT coins FROM round_results WHERE ability = ?", (ability,)
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def main():
    parser = argparse.ArgumentParser(description="Simulate Snail Matching Event rounds.")
    parser.add_argument(
        "--ability",
        nargs="+",
        choices=ABILITIES,
        default=ABILITIES,
        help="Which ability/abilities to simulate (default: all).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=200_000,
        help="Number of rounds to simulate per ability in this invocation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--pooled-stats",
        action="store_true",
        help="After simulating, also print stats pooled across ALL historical runs stored in results.db for each ability.",
    )
    args = parser.parse_args()

    print(f"Writing results to {DB_PATH}")
    for ability in args.ability:
        print(f"\nSimulating ability={ability!r} for {args.rounds:,} rounds...")
        coins_list, run_id = run_simulation(ability, args.rounds, args.seed)
        print_stats(ability, coins_list, pooled=False)

        if args.pooled_stats:
            pooled = load_pooled_coins(ability)
            print_stats(ability, pooled, pooled=True)


if __name__ == "__main__":
    main()
