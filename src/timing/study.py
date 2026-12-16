from solver import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from statistics import median
import csv,math
from itertools import product
from functools import lru_cache
EPS=[1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5]
LEVELS=[1.,.5,.2,.1,.05,.02]
SEEDS=list(range(12601,12631))
DEV=list(range(12501,12507))
SIZES=[30,100,200,400,800,1600]
def goals(s,tau):return EPS if (s==400 and tau==.1) else [1e-3]
def read(p):return json.loads(Path(p).read_text())
def writecsv(p,rows):
    with open(p,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def bound(m,p,q):return sup(p.q(agg(m,q)),q)/(1.-m.gamma)
def label(s,tau,seed):return f'{s}_{tau:g}_{seed}'
def cells():return [(s,.1) for s in SIZES]+[(400,t) for t in LEVELS if t!=.1]
def calid(method,eta,prod):return f'{method}_{eta:g}_{prod:g}'

WORKERS = int(os.environ.get("BENCH_WORKERS", "6"))
SMOKE = os.environ.get("BENCH_SMOKE") == "1"
if SMOKE:
    SIZES, LEVELS, SEEDS = [30], [.1], [12601]
