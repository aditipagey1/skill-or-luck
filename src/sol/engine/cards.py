"""Cards are ints 0-51: rank = c // 4 (0 = deuce ... 12 = ace), suit = c % 4."""
RANKS = "23456789TJQKA"
SUITS = "cdhs"


def parse(s):
    """'As' -> 51. 'As Kd' -> [51, 45]."""
    if " " in s.strip():
        return [parse(t) for t in s.split()]
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def show(c):
    return RANKS[c // 4] + SUITS[c % 4]
