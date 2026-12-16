"""Quick check of one camera log during a session: for every labelled sheet, frames answered correctly, wrongly and
abstained, and whether the digit is recognised (more than half of its frames correct, TRIM frames excluded at each end).
Also prints the frame range (to check that the board was not reset), the updates (UPD) and the benchmark lines (BEN).
Usage: python log_quickcheck.py <log file, or its name in Doc/logs>
Not used for the thesis numbers: those come from thesis_statistics.py, board_test.py and b4_board_results.py."""
import sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.config import LOGS, TRIM

path = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
if not path.exists():
    path = LOGS / path.name
L = [l.strip().split(',') for l in path.read_text(errors='ignore').splitlines()]
restarts = [i for i, p in enumerate(L) if p[:2] == ['LOG', '0']]
L = L[restarts[-1]:] if restarts else L
fr = {int(p[1]): (int(p[2]), float(p[3]), int(p[4])) for p in L if p[0] == 'FRM' and len(p) == 6}
lb = [(int(p[1]), p[2]) for p in L if p[0] == 'LBL' and len(p) == 3]
print(f'{path.name}: frames {min(fr)}-{max(fr)}, UPD {sum(p[0] == "UPD" for p in L)}, '
      f'BEN {[",".join(p[1:]) for p in L if p[0] == "BEN"]}, LOG {[",".join(p[2:]) for p in L if p[0] == "LOG"]}')
recognised = 0
for (f0, k), (f1, _) in zip(lb, lb[1:] + [(max(fr) + 1, '')]):
    if not (k.isdigit() or k == 'w'):
        continue
    ids = [f for f in range(f0 + TRIM, f1 - TRIM) if f in fr]
    n = len(ids)
    answers = collections.Counter(fr[f][0] for f in ids if fr[f][2])
    ok = answers.get(int(k), 0) if k.isdigit() else 0
    rec = k.isdigit() and 2 * ok > n
    recognised += rec
    print(f'  {k}: {n:4d} frames, correct {ok:4d}, wrong {sum(answers.values()) - ok:4d}, '
          f'abstained {n - sum(answers.values()):4d}  answers {dict(answers)}' + ('  RECOGNISED' if rec else ''))
print(f'digits recognised: {recognised} (a sheet shown twice is listed twice here)')
