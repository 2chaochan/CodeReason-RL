"""Reviewed, finite training-only cases. Never evaluate dataset code on the host."""
import itertools
import math


def additional_cases():
    """Return (contract, [(args, expected)]) using independent trusted oracles.

    Domains deliberately avoid source ambiguities (e.g. zero perfect squares,
    n=0 Jacobsthal, empty longest subsequences and nonpositive LCM inputs).
    Original assertions are always retained. These are training tests, not an
    independent assessment of generalization.
    """
    cases = {}
    def put(identifier, contract, values):
        cases[identifier] = {"contract": contract, "cases": values}

    strings = ["", "one", "a b c", "  red blue  ", "same same", "x  y", "a\tb", "a\nb", "! ?", "a b a", "long word", " last "]
    put(604, "Reverse whitespace-separated words, normalized to single spaces.",
        [((s,), " ".join(s.split()[::-1])) for s in strings])
    arrays = [[], [0], [1], [0, 0], [0, 2, 0, -1], [4, 3, 2], [-2, 0, -3, 0], [0, 0, 5], [5, 0, 0], [1, 0, 1], [0, -1, 2, 0, 3], [9, 8, 0, 7]]
    put(632, "Stably move integer zeroes to the end.",
        [((a,), [v for v in a if v != 0] + [0] * a.count(0)) for a in arrays])
    pairs = [((1,), (2,)), ((2,), (1,)), ((1,), (1,)), ((-2, 0), (-1, 1)), ((1, 2), (2, 2)), ((1, 2), (1, 3)), ((4, -2), (5, -1)), ((0, 0), (1, 1)), ((3, 2, 1), (4, 3, 2)), ((3, 2, 1), (4, 1, 2)), ((-3, -2), (-2, -1)), ((9, 9), (10, 8))]
    put(695, "Second tuple must be strictly greater at every corresponding index; equal lengths.",
        [((a, b), all(y > x for x, y in zip(a, b))) for a, b in pairs])
    put(707, "Total population count of all integers in inclusive range 1..n, n>=0.",
        [((n,), sum(v.bit_count() for v in range(1, n + 1))) for n in [0, 1, 3, 4, 7, 8, 15, 17, 31, 32, 63, 100]])
    list_pairs = [([], []), ([1], [1]), ([1], [2]), ([1, 1], [1, 2]), ([1, 2], [2, 1]), ([0, -1, 2], [0, -1, 2]), ([3, 3], [3, 3]), ([1], [1, 2]), ([1, 2, 3], [1]), ([0, 0], [1, 1]), ([-2, 4], [-2, 5]), ([9, 8, 7], [0, 8, 7])]
    put(723, "Count equal values at corresponding positions, stopping at the shorter list.",
        [((a, b), sum(x == y for x, y in zip(a, b))) for a, b in list_pairs])
    put(752, "Jacobsthal J1=1, J2=1; n>=1, Jn=J(n-1)+2J(n-2).",
        [((n,), (2**n - (-1)**n) // 3) for n in [1, 3, 6, 7, 8, 9, 10, 11, 12, 14, 17, 20]])
    differences = [[0, 0], [-5, 5], [100, 3, 50], [8, 2, 7], [-8, -2, -5], [9, 9, 1], [4, 1], [1000, 2000, 3001], [-1, 0, 2], [2, 10, 6, 5], [0, 7, 14], [6, 3, 0, -3]]
    put(763, "Minimum absolute pair difference; n equals input size >=2.",
        [((tuple(a), len(a)), min(abs(x-y) for x, y in itertools.combinations(a, 2))) for a in differences])
    odd_arrays = [[], [5], [-2], [0, 0], [1, 2], [1, -2, 3], [2, 2, 2], [-1, -2, -3, -4], [0, 3, 0, 4], [4, 3, 2, 1], [1, 0, 1, 0, 1], [2, -1, 0, 3, 4, 1]]
    put(782, "Sum all contiguous subarray sums having odd length.",
        [((a,), sum(sum(a[i:j]) for i in range(len(a)) for j in range(i+1, len(a)+1) if (j-i)%2)) for a in odd_arrays])
    put(803, "Perfect square over strictly positive integers; no zero convention added.",
        [((n,), math.isqrt(n)**2 == n) for n in [1, 2, 4, 8, 9, 15, 16, 25, 26, 49, 81, 100]])
    put(855, "Even parity counts set bits, including zero bits set for integer zero.",
        [((n,), n.bit_count()%2 == 0) for n in [0, 1, 2, 3, 7, 8, 15, 16, 31, 63, 64, 255]])
    sequences = [[1], [2, 2], [-2, -1, 0], [8, 1, 3, 2], [10, 20, 30], [5, 4, 3, 2, 1], [1, 1, 2, 4, 5, 6], [0, -1, -2, 8], [9, 7, 8, 3], [100, 101, 103], [4, 4, 4, 5], [2, 3, 4, 9, 10]]
    def longest(a):
        s = set(a)
        return max(sum(all(x+k in s for k in range(j+1)) for j in range(len(s))) for x in s)
    put(863, "Longest run of consecutive integer values, duplicates ignored, nonempty input.",
        [((a, len(a)), longest(a)) for a in sequences])
    multiplications = [([], 3), ([1, -2], 0), ([0, 2], -3), ([3], 4), ([1, 1], 2), ([-1, -2], -2), ([5, 0], 1), ([2, 4], 3), ([7], -1), ([0], 9), ([1, 2, 3], 5), ([-4, 2], 2)]
    put(865, "Multiply each list element by scalar n (not list repetition).",
        [((a, n), [x*n for x in a]) for a, n in multiplications])
    last_words = ["", " ", "a", "a b", "word ", "  word", "a  bb ", "one two three", "  a   zzz   ", "hello!", "x y z", "spaces only   "]
    put(868, "Last space-delimited word length after trimming; empty input returns zero.",
        [((s,), len(s.strip().split(" ")[-1])) for s in last_words])
    lcms = [(1, 1), (1, 9), (9, 1), (3, 3), (6, 8), (7, 11), (12, 18), (18, 12), (5, 20), (14, 21), (9, 10), (16, 24)]
    put(876, "LCM of two strictly positive integers.", [((a, b), math.lcm(a, b)) for a, b in lcms])
    iso = [("", ""), ("a", "x"), ("aa", "xy"), ("ab", "xx"), ("aba", "xyx"), ("foo", "bar"), ("egg", "add"), ("abc", "def"), ("abb", "cdd"), ("abab", "xyyx"), ("aaaa", "bbbb"), ("abca", "xyzx")]
    def pattern(s):
        return [s.index(c) for c in s]
    put(885, "Bijective character renaming of equal-length strings.",
        [((a, b), pattern(a) == pattern(b)) for a, b in iso])
    products = [[1, 2, 3], [-10, -10, 5, 2], [-5, -4, -3, -2], [0, 0, 0], [-1, 0, 2, 3], [4, 4, 4], [-10, 1, 2, 9], [100, -2, -3, 0], [1, 1, 2, 2], [-9, -8, 0, 1, 2], [0, 2, 4, 6], [-1, -2, -3]]
    put(911, "Maximum product of three distinct positions; signed integers, length>=3.",
        [((a,), max(math.prod(c) for c in itertools.combinations(a, 3))) for a in products])
    changes = [([1], 0), ([1], 5), ([2], 3), ([2], 6), ([1, 2], 4), ([2, 3], 7), ([1, 3, 4], 6), ([3, 5], 1), ([2, 5, 7], 12), ([1, 2, 5], 10), ([4, 6], 8), ([3, 4], 12)]
    def ways(coins, total):
        # Enumerate counts independently of the reference's dynamic program.
        return sum(sum(c*k for c, k in zip(coins, counts)) == total
                   for counts in itertools.product(*(range(total//c+1) for c in coins)))
    put(918, "Unordered unlimited coin combinations, distinct positive denominations, m=len(S), n>=0.",
        [((a, len(a), n), ways(a, n)) for a, n in changes])
    tuples = [(), (0,), (1,), (-1,), (2, 3), (-2, 3), (-2, -3), (0, 100, -4), (1, 1, 1), (2, 2, 2, 2), (-1, -1, -1), (5, -2, 4)]
    put(925, "Product of all tuple entries, including multiplicative identity for empty tuple.",
        [((a,), math.prod(a)) for a in tuples])
    put(957, "One-based position of least significant set bit; n strictly positive.",
        [((n,), (n & -n).bit_length()) for n in [1, 2, 3, 4, 5, 6, 8, 24, 32, 40, 255, 1024]])
    roman = {2:"II", 3:"III", 9:"IX", 14:"XIV", 19:"XIX", 40:"XL", 44:"XLIV", 90:"XC", 400:"CD", 944:"CMXLIV", 1994:"MCMXCIV", 3999:"MMMCMXCIX"}
    put(958, "Conventional subtractive Roman numerals for integers 1..3999.",
        [((n,), answer) for n, answer in roman.items()])
    return cases
