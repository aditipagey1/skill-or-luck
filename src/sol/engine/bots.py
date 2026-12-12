"""Rule-based bots with 4 parameters (p1.md task 1.3). The zoo lives in configs/bots.yaml."""
import pathlib
from dataclasses import dataclass

import yaml

from sol.engine.equity import equity_vs_random, preflop_top_frac

ROOT = pathlib.Path(__file__).resolve().parents[3]
POT, HALF, SHOVE = 1.0, 0.5, float("inf")  # bet sizes as a fraction of the pot after calling


@dataclass
class Bot:
    name: str
    open_pct: float     # play pre-flop if the hand is in the top open_pct of hands
    aggr: float         # prob of betting/raising when the rule allows it
    bluff: float        # prob of betting/raising with weak equity (< 0.3)
    call_margin: float  # extra equity above pot odds needed to call

    def act(self, hole, board, street, pot, to_call, facing_raise, rng):
        """Return (kind, size): kind in {"fold", "call", "raise"}; call with to_call = 0 is a check."""
        if street == 0:
            top = preflop_top_frac(hole[0], hole[1])
            if not facing_raise:
                if top > self.open_pct:
                    return ("fold", 0)
                return ("raise", POT) if rng.random() < self.aggr else ("call", 0)
            if top > self.open_pct / 2:
                return ("fold", 0)
            if top <= 0.05 and rng.random() < self.aggr:
                return ("raise", POT)
            return ("call", 0)

        eq = equity_vs_random(hole, board, 100, rng)
        u = rng.random()
        if to_call == 0:
            if eq > 0.8 and u < self.aggr:
                return ("raise", POT)
            if eq > 0.65 and u < self.aggr:
                return ("raise", HALF)
            if eq < 0.3 and u < self.bluff:
                return ("raise", HALF)
            return ("call", 0)
        if eq > 0.85 and u < self.aggr:
            return ("raise", POT)
        if eq >= to_call / (pot + to_call) + self.call_margin:
            return ("call", 0)
        if eq < 0.3 and u < self.bluff:
            return ("raise", POT)
        return ("fold", 0)


class AlwaysShove(Bot):
    """Test bot: shoves every decision (calls when it can no longer raise)."""

    def __init__(self):
        super().__init__("shove", 1.0, 1.0, 0.0, 0.0)

    def act(self, *args, **kwargs):
        return ("raise", SHOVE)


def load_zoo(path=ROOT / "configs" / "bots.yaml"):
    spec = yaml.safe_load(pathlib.Path(path).read_text())["bots"]
    return {name: Bot(name, **params) for name, params in spec.items()}
