"""Sequential MP tuning and a shared-start, large-budget refinement experiment."""
import hashlib

from .run import DR, VR, context, dump, score
from .methods import CrewBudget, Solution, solve_model
from sampled.algorithms import PairedSampler
import numpy as np


PILOT_SEED = 190011
PILOT = 256
BATCHES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
SCALES = (.25, .5, .75, 1., 1.125, 1.25, 1.375, 1.5, 1.75, 2.)
BASE_STEPS = (.02, .25, .60)
BASELINE_GRIDS = {
    DR: [dict(batch=n, scale=h) for n in (256, 512, 1024, 2048, 4096) for h in (.5, 1., 2.)],
    VR: [dict(batch=n, epoch_steps=1024//n, scale=h) for n in (16, 32, 64, 128) for h in (.5, 1., 2.)],
}


def mp_config(batch, h):
    x, q, u = (h * t for t in BASE_STEPS)
    return dict(batch=batch, h=h, mass_step=x, q_step=q, dual_step=u)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def load_start(output):
    with np.load(output/"refinement_start.npz", allow_pickle=False) as d:
        solution = Solution(d["value"], d["q"], d["policy"], d["nature"],
                            float(d["error_bound"]), int(d["backups"]))
        return solution, d["counts"]


def prepare_start(output):
    mdp, _, problem, meta, reference = context()
    budget = CrewBudget(problem, meta["action_cost"], meta["budget_cap"])
    path = output/"refinement_start.npz"
    if not path.exists():
        counts = PairedSampler(mdp.transition, PILOT_SEED).draw_counts(PILOT)
        initial = solve_model(problem, budget, counts/PILOT, np.zeros(problem.states))
        tmp = output/"refinement_start.tmp.npz"
        np.savez_compressed(tmp, counts=counts, **vars(initial))
        tmp.replace(path)
    initial, counts = load_start(output)
    if not np.all(counts.sum(2) == PILOT):
        raise RuntimeError("Incorrect pilot counts")
    q_error, loss = score(problem, budget, mdp.transition, reference, initial.q, initial.policy)
    manifest = dict(pilot_seed=PILOT_SEED, samples_per_row=PILOT, total_samples=PILOT*problem.rows,
                    q_hash=digest(initial.q), policy_hash=digest(initial.policy), center_hash=digest(initial.value),
                    counts_hash=digest(counts), snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    initial_q_error=q_error, initial_policy_loss=loss)
    dump(output/"start_audit.json", manifest)
    return manifest
class Cursor:
    """Expose prefix-limited count batches. A new cursor replays the same draws."""
    def __init__(self, bank, edges):
        self.bank, self.edges = bank, edges
        self.index = self.samples_per_row = self.limit = 0
        self.counts = np.zeros(bank.shape[1:], dtype=np.int64)

    def draw_counts(self, n):
        end = self.samples_per_row + n
        if n <= 0 or end > self.limit:
            raise RuntimeError("Attempt to read beyond the available samples")
        following = int(np.searchsorted(self.edges, end))
        if self.edges[following] != end:
            raise RuntimeError("Requested batch is not in the shared tape partition")
        if following == self.index + 1:
            chunk = self.bank[self.index].astype(np.int64)
        else:
            chunk = self.bank[self.index:following].sum(0, dtype=np.int64)
        self.counts += chunk
        self.index, self.samples_per_row = following, end
        return chunk
