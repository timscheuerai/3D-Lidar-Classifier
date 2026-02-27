"""KNN-based label propagation for filling unlabelled points.

This module provides spatial label propagation using KNN majority voting.
Previously also contained multi-view fusion logic — that was removed with
the switch from SAM2+CLIP 2D->3D lifting to direct PTv3 3D inference.

The ``propagate_labels_knn`` function is used by the PTv3 postprocessor
to fill low-confidence points via spatial neighbourhood voting.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from app.config import CONFIDENCE_THRESHOLD, KNN_NEIGHBORS

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Sentinel value that marks a point as unlabelled.
UNLABELLED: int = -1


# ---------------------------------------------------------------------------
# KNN-based label propagation (batch, using scipy cKDTree)
# ---------------------------------------------------------------------------

def propagate_labels_knn(
    xyz: NDArray[np.floating],
    labels: NDArray[np.int32],
    k: int = KNN_NEIGHBORS,
    min_agreement: int = 3,
) -> NDArray[np.int32]:
    """Propagate labels to unlabelled points using batch KNN majority voting.

    Uses ``scipy.spatial.cKDTree`` for efficient batch nearest-neighbour
    queries over the labelled subset.  All unlabelled points are queried in
    a single vectorised call.

    Parameters
    ----------
    xyz:
        Point positions, shape ``(N, 3)``.
    labels:
        Label array of shape ``(N,)`` with dtype ``int32``.  Unlabelled
        entries must be ``-1``.  **Modified in-place** and also returned.
    k:
        Number of nearest labelled neighbours to consider.
    min_agreement:
        Minimum number of neighbours (out of *k*) that must agree on a
        label for it to be propagated.

    Returns
    -------
    labels:
        The updated label array (same object as the input, modified
        in-place).
    """
    if min_agreement < 1 or min_agreement > k:
        raise ValueError(
            f"min_agreement must be in [1, {k}], got {min_agreement}."
        )

    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected xyz of shape (N, 3), got {xyz.shape}.")

    labelled_mask = labels != UNLABELLED
    unlabelled_indices = np.nonzero(~labelled_mask)[0]

    if unlabelled_indices.size == 0:
        logger.info("No unlabelled points — nothing to propagate.")
        return labels

    n_labelled = int(labelled_mask.sum())
    if n_labelled == 0:
        logger.warning("No labelled points available — cannot propagate.")
        return labels

    # Build a cKDTree over the *labelled* subset for batch querying.
    labelled_indices = np.nonzero(labelled_mask)[0]
    labelled_xyz = xyz[labelled_indices]

    tree = cKDTree(labelled_xyz)

    # Batch query: find k nearest labelled neighbours for ALL unlabelled
    # points in one call (internally parallelised in C).
    query_points = xyz[unlabelled_indices]
    actual_k = min(k, n_labelled)
    _, nn_sub_indices = tree.query(query_points, k=actual_k, workers=-1)

    # nn_sub_indices: (U, actual_k) — indices into labelled_xyz.
    # Handle case where actual_k == 1 (query returns 1-D array).
    if nn_sub_indices.ndim == 1:
        nn_sub_indices = nn_sub_indices[:, np.newaxis]

    # Map subset indices -> global indices -> labels.
    nn_global_indices = labelled_indices[nn_sub_indices]   # (U, actual_k)
    nn_labels = labels[nn_global_indices]                  # (U, actual_k)

    # Vectorised majority vote.
    propagated_count = 0

    max_label_val = int(labels[labelled_indices].max()) + 1

    if max_label_val < 1024:
        # Fast vectorised vote via one-hot accumulation.
        U = nn_labels.shape[0]
        vote_matrix = np.zeros((U, max_label_val), dtype=np.int32)
        for col in range(nn_labels.shape[1]):
            np.add.at(vote_matrix, (np.arange(U), nn_labels[:, col]), 1)

        best_vote_label = vote_matrix.argmax(axis=1)
        best_vote_count = vote_matrix[np.arange(U), best_vote_label]

        accept_mask = best_vote_count >= min_agreement
        labels[unlabelled_indices[accept_mask]] = best_vote_label[accept_mask].astype(np.int32)
        propagated_count = int(accept_mask.sum())
    else:
        # Fallback: per-row vote (rare case with huge label spaces).
        for i, u_idx in enumerate(unlabelled_indices):
            row = nn_labels[i]
            unique_labels, counts = np.unique(row, return_counts=True)
            best_pos = int(np.argmax(counts))
            if int(counts[best_pos]) >= min_agreement:
                labels[u_idx] = unique_labels[best_pos]
                propagated_count += 1

    logger.info(
        "KNN propagation: labelled %d / %d unlabelled points (k=%d, min_agreement=%d).",
        propagated_count,
        unlabelled_indices.size,
        k,
        min_agreement,
    )

    return labels
