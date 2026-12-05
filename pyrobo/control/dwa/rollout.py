"""DWA feasibility combines full-horizon and one-cycle brake assessments."""
from dataclasses import dataclass
import numpy as np

from ...geometry.sweep import swept_clearances


@dataclass(slots=True)
class MotionBatch:
    search_commands: np.ndarray
    native_commands: np.ndarray
    prediction: object
    feasible: np.ndarray
    clearance: np.ndarray
    costs: np.ndarray
    constraint_masks: dict[str, np.ndarray]
    cost_terms: dict[str, np.ndarray]


def evaluate_safety(predictor, state, native, dt, world, bounds, *, diagnostics=False, full_clearance=False):
    """Check every branch for eligible candidates; keep a witness for rejected ones.

    full_clearance also measures later branches of rejected candidates. It does
    not change feasibility or the clearance of any executable command.
    """
    predicted = predictor.predict(state, native, dt, diagnostics=diagnostics)
    immediate = (predicted if predictor.prediction_time <= dt + 1e-12 else
                 predictor.predict(state, native, dt, stop_only=True))
    def clearance(batch, rows=slice(None)):
        return swept_clearances(predictor.codec.poses(batch.states[rows]), batch.sweep[rows], world,
                                predictor.footprint, bounds, batch.valid_time_mask[rows])
    clear = clearance(predicted)
    def check_remaining(batch):
        # Once a candidate collides it is rejected. Additional brake sweeps
        # cannot make it feasible; retain that collision witness. Every still
        # eligible candidate must pass all delayed/immediate delivery checks.
        # Full batch diagnostics retain the minimum across every branch.
        rows = np.arange(len(clear)) if full_clearance else np.flatnonzero(clear > 0.)
        if len(rows):
            clear[rows] = np.minimum(clear[rows], clearance(batch, rows))
    if immediate is not predicted:
        check_remaining(immediate)
    stopped = predicted.stopped & immediate.stopped
    finite = np.isfinite(predicted.states).all(axis=(1, 2)) & np.isfinite(immediate.states).all(axis=(1, 2))
    if predictor.latency:
        early = predictor.predict(state, native, dt, stop_only=True, delayed=False)
        check_remaining(early)
        stopped &= early.stopped
        finite &= np.isfinite(early.states).all(axis=(1, 2))
    masks = {'collision_free': clear > 0., 'stop_reachable': stopped, 'model_finite': finite}
    return predicted, clear, masks
