"""From aggregate matrices to the exchange contrasts. Python 3.10+, standard library."""
import json
from pathlib import Path
from statistics import mean
from math import isclose
from functools import lru_cache


def solve(cost):
    """Maximum fixed assignment by subset DP, independent of the paper's SciPy solver."""
    n=len(cost)
    @lru_cache(None)
    def best(mask):
        i=mask.bit_count()
        if i==n:return 0
        return max(cost[i][j]+best(mask | (1<<j)) for j in range(n) if not mask & (1<<j))
    return best(0)/n


def diagonal(m):return mean(r[i] for i,r in enumerate(m))

def off(m):return mean(x for i,r in enumerate(m) for j,x in enumerate(r) if i!=j)


def report(obj):
    loss=obj['loss'];term=obj['interaction'];n=len(loss);a=diagonal(loss);u=off(loss)
    i=mean(obj['isolated']);j=mean(obj['self']);s=mean(obj['shared']);delta=solve(term)-diagonal(term)
    assert isclose(solve(loss)-a,delta,abs_tol=1e-11)
    assert isclose(u-a,off(term)-diagonal(term),abs_tol=1e-11)
    assert all(isclose(loss[r][c]-loss[r][0]-loss[0][c]+loss[0][0],term[r][c]-term[r][0]-term[0][c]+term[0][0],abs_tol=1e-11) for r in range(n) for c in range(n))
    print('D+'+obj['lead'],f'I={i:.6f} self={j:.6f} U={u:.6f} A={a:.6f} shared={s:.6f}')
    print('Sequential shares (%)',*[round(100*x/(i-a),3) for x in [i-j,j-u,u-a]])
    print(f'Worst fixed exchange: cost {delta:.7f}; {(1-delta/(i-a))*100:.3f}% of gain retained')
    cells=[100*(1-x/b) for row,b in zip(loss,obj['isolated']) for x in row]
    print(f'Better than isolated: {sum(x>0 for x in cells)}/{len(cells)}; range {min(cells):.4f}% to {max(cells):.4f}%')
    print(f'Shared over isolated: {100*(1-s/i):.4f}%; shared over separate: {100*(1-s/a):.4f}%')

if __name__=='__main__':
    for data in json.loads(Path(__file__).with_name('summary.json').read_text())['issued']:report(data)
