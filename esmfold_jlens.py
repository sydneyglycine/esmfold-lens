# Adapted from anthropics/jacobian-lens (Apache-2.0, Copyright 2026 Anthropic PBC).
# Changed from the original: rewritten for ESMFold's folding trunk (see the docstring below).
# Modifications copyright 2026 sydneyglycine, also under the Apache License 2.0 (see LICENSE-APACHE).
# SPDX-License-Identifier: Apache-2.0
"""A Jacobian lens for ESMFold's folding trunk.

What the original does (for language models)
--------------------------------------------
The Jacobian lens reads out an intermediate activation ``h_l`` by (1) linearly
mapping it into the *final* layer's coordinates with the average Jacobian
``J_l = E[ d h_final / d h_l ]`` and (2) decoding that with the model's own
output head. You are asking: "if this intermediate state were handed to the
rest of the network, what would it be poised to output?"

What changes for ESMFold
------------------------
ESMFold's folding trunk is a stack of 48 blocks that update TWO streams per
block (a "stream" is just a running state that every block rewrites):

* ``pair``: one 128-number vector for every PAIR of residues (an L x L map).
  The model's own head reads it out as a *distogram* (a probability
  distribution over 64 distance bins for each residue pair). This is the
  natural analogue of "next-token logits", and it is the default here.
* ``seq``:  one 1024-number vector per residue. The model's ``lm_head`` reads
  it out as amino-acid logits. Optional, about 8x slower to fit.

Two deliberate differences from the original (design choices of this
adaptation, not the paper's):

1. The original sums the gradient over all *later* token positions (language
   models are causal). ESMFold is not causal and a pair has no "later", so the
   default estimator here is ``"diag"``: it estimates the Jacobian of each
   pair's final state with respect to *its own* earlier state (averaged over
   pairs), using random +/-1 cotangents so it still costs one backward pass
   per output channel. ``estimator="sum"`` reproduces the original reduction
   (summing influence on every target pair) if you want to compare.
2. The trunk is recycled (run several times, feeding its output back in). We
   read out the LAST pass, which is the pass the structure module actually
   uses. How many passes there are is a setting (``num_recycles``: ``None`` =
   ESMFold's default of 4 passes, ``0`` = a single pass). A lens remembers the
   setting its averages were fitted under, runs the model at that setting every
   time, and refuses to be used at another one (see ``recycles``).

What we ended up using: the centered identity lens
--------------------------------------------------
A control showed that the fitted Jacobian was WORSE than doing nothing (the
identity matrix) at every block, and that the real improvement came from
*centering*: subtracting each block's average state and adding the last
block's average before decoding. So the main lens in the notebook is the
"centered identity lens" (``identity_lens``), which needs forward passes only.
The Jacobian fit (``fit``) is kept so the comparison can be re-run.

Everything below is written to be read. Start with ``ESMFoldTrunk`` (how we
get at the model's insides), then ``TrunkLens.transport`` and
``identity_lens`` (the lens we use), then ``scan_blocks`` (how a protein is
scored block by block). ``jacobian_for_prompt`` is the Jacobian estimator.
"""

from __future__ import annotations

import logging
import math
import os
import time
import warnings
from collections.abc import Sequence
from contextlib import contextmanager

import torch
from transformers.models.esm.openfold_utils import residue_constants

logger = logging.getLogger(__name__)

STREAMS = ("pair", "seq")
_STREAM_IDX = {"seq": 0, "pair": 1}  # blocks return (sequence_state, pairwise_state)

# AlphaFold/OpenFold distogram convention: 64 bins, 63 edges between 2.3125 and
# 21.6875 angstroms (bin 0 = "closer than the first edge", last bin = "farther
# than the last edge"). ESMFold follows it, but transformers' port does not
# contain these numbers, so ``check_distogram_bins`` below lets you verify them
# against the real model before trusting any distance read out of a lens.
DISTO_MIN, DISTO_MAX, DISTO_BINS = 2.3125, 21.6875, 64


class _Stop(Exception):
    """Raised from a hook to abandon the forward pass once we have what we need."""


# ---------------------------------------------------------------------------
# 1. Getting at the model's insides
# ---------------------------------------------------------------------------
class BlockRecorder:
    """Records one stream of the trunk's blocks while the model runs.

    A *forward hook* is a function PyTorch calls each time a layer finishes.
    Ours stores that layer's output in ``self.activations[block_index]``. The
    trunk runs several times (recycling) and the last run overwrites the
    earlier ones, which is the run we want.

    Args:
        blocks: ``model.trunk.blocks``.
        at: block indices to record.
        stream: ``"pair"`` or ``"seq"``.
        root_at: if given, the recorded tensor at this block is swapped for a
            fresh copy marked ``requires_grad``. That makes it the root of the
            autograd graph, so gradients only have to flow from here on.
        stop_after: if given, abandon the forward pass right after this block
            (in the last, gradient-tracking recycle only). Saves running the
            structure module and heads when fitting.
    """

    def __init__(self, blocks, at, stream, *, root_at=None, stop_after=None):
        self.blocks = blocks
        self.indices = sorted(set(at) | ({root_at} if root_at is not None else set()))
        self.stream_idx = _STREAM_IDX[stream]
        self.root_at = root_at
        self.stop_after = stop_after
        self.activations: dict[int, torch.Tensor] = {}
        self._handles = []

    def _make_hook(self, index):
        def hook(module, inputs, output):
            replaced = None
            if index == self.root_at and torch.is_grad_enabled():
                out = list(output)
                out[self.stream_idx] = out[self.stream_idx].detach().requires_grad_(True)
                replaced = tuple(out)
                output = replaced
            self.activations[index] = output[self.stream_idx]
            if index == self.stop_after and torch.is_grad_enabled():
                raise _Stop()
            return replaced

        return hook

    def __enter__(self):
        for i in self.indices:
            self._handles.append(self.blocks[i].register_forward_hook(self._make_hook(i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []


class ESMFoldTrunk:
    """Thin adapter around a Hugging Face ``EsmForProteinFolding``.

    It freezes the weights (we only want gradients with respect to
    activations, never to weights), and offers ``encode`` / ``forward`` /
    ``readout``, the three things the lens needs.

    Args:
        model: ``EsmForProteinFolding`` (e.g. ``from_pretrained("facebook/esmfold_v1")``).
            Keep the trunk in float32. The ESM-2 language model underneath may be
            half precision to save memory (``model.esm = model.esm.half()``).
        num_recycles: passed to the model. ``None`` = the model's default (4).
    """

    def __init__(self, model, num_recycles: int | None = None):
        model.eval()
        model.requires_grad_(False)
        self.model = model
        self.num_recycles = num_recycles
        self.blocks = model.trunk.blocks
        self.n_blocks = len(self.blocks)
        trunk_cfg = model.config.esmfold_config.trunk
        self.dims = {"seq": trunk_cfg.sequence_state_dim, "pair": trunk_cfg.pairwise_state_dim}

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode(self, seq: str, max_length: int | None = None) -> torch.Tensor:
        """Amino-acid string -> ``[1, L]`` integer tensor (AlphaFold residue order)."""
        seq = seq.strip().upper()
        if max_length is not None:
            seq = seq[:max_length]
        onehot = residue_constants.sequence_to_onehot(
            sequence=seq, mapping=residue_constants.restype_order_with_x, map_unknown_to_x=True
        )
        return torch.from_numpy(onehot).argmax(dim=1)[None].to(self.device)

    def forward(self, aa: torch.Tensor):
        B, L = aa.shape
        return self.model(
            aa,
            attention_mask=torch.ones_like(aa),
            position_ids=torch.arange(L, device=aa.device).expand(B, -1),
            num_recycles=self.num_recycles,
        )

    def readout(self, stream: str, h: torch.Tensor) -> torch.Tensor:
        """The model's own output head for a stream.

        pair: ``[..., L, L, 128] -> [..., L, L, 64]`` distogram logits (symmetrised
        exactly as the model does). seq: ``[..., L, 1024] -> [..., L, n_tokens]``.
        """
        if stream == "pair":
            logits = self.model.distogram_head(h)
            return (logits + logits.transpose(-3, -2)) / 2
        return self.model.lm_head(h)


# ---------------------------------------------------------------------------
# Recycling: how many times the trunk runs
# ---------------------------------------------------------------------------
# ESMFold runs the whole 48-block trunk several times. Each pass starts from the
# previous pass's final states plus a distance map of the previous pass's
# structure, so in the LAST pass, block 0 already carries the previous answer.
#
# The setting is ``num_recycles``, as in the model itself:
#   * ``None`` = ESMFold's default. In transformers that is ``config.max_recycles``
#     passes, 4 for esmfold_v1.
#   * ``0`` = ONE pass: block 0 really is the start.
#   * ``n`` = n + 1 passes. Careful: ``3`` gives the same 4 passes as ``None``,
#     and ``4`` gives 5 (that is how transformers counts).

class _Unset:
    """Marker for "not given": use the lens's own setting."""

    def __repr__(self):
        return "the lens's own setting"


_UNSET = _Unset()


def recycles_label(n) -> str:
    """Human-readable name of a recycling setting, for printouts and plot titles."""
    if n is None:
        return "ESMFold default (4 passes)"
    return "1 pass (no recycling)" if n == 0 else f"{n + 1} passes"


def recycles_tag(n) -> str:
    """Short tag of a recycling setting, for file names and table columns: 'default', '1pass', '3pass'..."""
    return "default" if n is None else f"{n + 1}pass"


@contextmanager
def recycles(trunk: ESMFoldTrunk, n):
    """Temporarily run the model with ``n`` recycles (``None`` = default, ``0`` = one pass).

    Every forward pass a lens makes goes through this, so the trunk's own setting
    is put back afterwards and nothing leaks into the rest of the notebook."""
    old = trunk.num_recycles
    trunk.num_recycles = n
    try:
        yield
    finally:
        trunk.num_recycles = old


# ---------------------------------------------------------------------------
# 2. Fitting: the average Jacobian
# ---------------------------------------------------------------------------
def _valid_positions(stream: str, L: int, min_seq_sep: int) -> torch.Tensor:
    """Flat indices of the positions that enter the average.

    For ``pair`` we skip the diagonal (a residue paired with itself is a
    trivial distance of zero); ``min_seq_sep=1`` does exactly that.
    """
    if stream == "seq":
        return torch.arange(L)
    i = torch.arange(L)
    keep = (i[:, None] - i[None, :]).abs() >= min_seq_sep
    return keep.flatten().nonzero()[:, 0]


def _check_blocks(source_blocks, target_block, n_blocks):
    target = n_blocks - 1 if target_block is None else target_block % n_blocks
    if source_blocks is None:
        source_blocks = list(range(target))
    sources = sorted({b % n_blocks for b in source_blocks})
    if not sources or sources[-1] >= target:
        raise ValueError(f"source blocks must be non-empty and all < target block {target}; got {sources}")
    return sources, target


def jacobian_for_prompt(
    trunk: ESMFoldTrunk,
    seq: str,
    stream: str,
    source_blocks: Sequence[int] | None,
    *,
    target_block: int | None = None,
    dim_batch: int = 1,
    estimator: str = "diag",
    min_seq_sep: int = 1,
    crop_len: int | None = None,
    generator: torch.Generator | None = None,
):
    """Estimate ``J_l`` (``[d, d]``) for every source block from ONE sequence.

    Row ``k`` of ``J_l`` answers: "if I nudge each channel of the block-``l``
    state, how much does channel ``k`` of the final state move?" We get one row
    per backward pass by injecting a "cotangent": a vector that says "I only
    care about output channel k". Backpropagating it gives, at every earlier
    position, the sensitivity of channel k.

    * ``estimator="sum"`` (original paper's reduction): cotangent = 1 at every
      valid target position. The gradient at a source position is then the
      total influence on channel k at ALL target positions, which we average
      over source positions.
    * ``estimator="diag"`` (default here): cotangent = a random sign (+1/-1)
      at each target position. Multiplying the resulting gradient by the same
      sign at the source keeps only the influence of a position on ITSELF and
      cancels the cross-terms on average (the Hutchinson trick). It is
      unbiased and the noise shrinks as more positions/sequences are averaged.

    ``dim_batch`` rows are computed per backward pass by replicating the input
    along the batch axis (more memory, same total compute).

    Returns ``(jacobians, L, n_valid)``, jacobians = ``{block: Tensor[d, d]}`` on CPU.
    """
    if estimator not in ("diag", "sum"):
        raise ValueError("estimator must be 'diag' or 'sum'")
    source_blocks, target_block = _check_blocks(source_blocks, target_block, trunk.n_blocks)
    aa = trunk.encode(seq, max_length=crop_len)
    L = aa.shape[1]
    d = trunk.dims[stream]
    valid = _valid_positions(stream, L, min_seq_sep).to(trunk.device)
    n_valid = len(valid)
    if n_valid == 0:
        raise ValueError(f"sequence too short (L={L}) for min_seq_sep={min_seq_sep}")

    jac = {b: torch.zeros(d, d) for b in source_blocks}
    B = dim_batch
    n_passes = math.ceil(d / B)

    with (
        BlockRecorder(
            trunk.blocks,
            at=[*source_blocks, target_block],
            stream=stream,
            root_at=source_blocks[0],
            stop_after=target_block,
        ) as rec,
        torch.enable_grad(),
    ):
        try:
            trunk.forward(aa.expand(B, -1).contiguous())
        except _Stop:
            pass
        target = rec.activations[target_block]  # [B, L, d] or [B, L, L, d]
        sources = [rec.activations[b] for b in source_blocks]

        for pass_idx, start in enumerate(range(0, d, B)):
            n = min(B, d - start)
            if estimator == "diag":
                eps = (
                    torch.randint(0, 2, (n, n_valid), generator=generator, device="cpu").float() * 2 - 1
                ).to(trunk.device)
            else:
                eps = torch.ones(n, n_valid, device=trunk.device)
            cot = torch.zeros_like(target)
            cot_flat = cot.view(B, -1, d)
            for b in range(n):
                cot_flat[b, valid, start + b] = eps[b]
            grads = torch.autograd.grad(
                target, sources, grad_outputs=cot, retain_graph=pass_idx < n_passes - 1
            )
            for blk, g in zip(source_blocks, grads, strict=True):
                rows = g.reshape(B, -1, d)[:n][:, valid, :].float()
                if estimator == "diag":
                    rows = rows * eps[:, :, None]
                jac[blk][start : start + n] = rows.mean(dim=1).cpu()
            del grads
    return jac, L, n_valid


def _atomic_save(obj, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit(
    trunk: ESMFoldTrunk,
    seqs: Sequence[str],
    *,
    stream: str = "pair",
    source_blocks: Sequence[int] | None = None,
    target_block: int | None = None,
    dim_batch: int = 1,
    estimator: str = "diag",
    min_seq_sep: int = 1,
    crop_len: int | None = 40,
    seed: int = 0,
    checkpoint_path: str | None = None,
    resume: bool = True,
) -> TrunkLens:
    """Average ``jacobian_for_prompt`` over ``seqs`` and return a ``TrunkLens``.

    ``crop_len`` truncates each sequence to bound memory. The autograd graph through 48 blocks of
    L x L maps grows roughly with L squared: measured here at the real trunk size, the graph needed
    ~0.9 GB at L=24 and ~2.6 GB at L=40, so expect ~3.7 GB at 48 and ~6.5 GB at 64 (plus the
    model's weights). Raise it if you have a bigger GPU. Use diverse sequences: the lens is an
    average over "typical proteins". Checkpoints let you resume after a Colab disconnect.
    """
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}")
    source_blocks, target_block = _check_blocks(source_blocks, target_block, trunk.n_blocks)
    d = trunk.dims[stream]
    gen = torch.Generator().manual_seed(seed)

    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        st = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        for key, want in (("source_blocks", source_blocks), ("target_block", target_block), ("stream", stream),
                          ("num_recycles", trunk.num_recycles)):
            # .get: checkpoints saved by older versions of this code have no num_recycles (they used the default, None)
            if st.get(key) != want:
                raise ValueError(f"checkpoint has {key}={st[key]!r}, not {want!r}; pass resume=False")
        jsum, n_done, next_idx = st["jsum"], st["n_done"], st["next_idx"]
        gen.manual_seed(seed + next_idx)
        logger.info("resuming: %d/%d sequences already done", next_idx, len(seqs))
    else:
        jsum = {b: torch.zeros(d, d) for b in source_blocks}
        n_done = next_idx = 0

    def checkpoint():
        if checkpoint_path:
            _atomic_save(
                dict(jsum=jsum, n_done=n_done, next_idx=next_idx, source_blocks=source_blocks,
                     target_block=target_block, stream=stream, num_recycles=trunk.num_recycles),
                checkpoint_path,
            )

    for idx, seq in enumerate(seqs):
        if idx < next_idx:
            continue
        t0 = time.perf_counter()
        try:
            jac, L, n_valid = jacobian_for_prompt(
                trunk, seq, stream, source_blocks, target_block=target_block, dim_batch=dim_batch,
                estimator=estimator, min_seq_sep=min_seq_sep, crop_len=crop_len, generator=gen,
            )
        except ValueError as exc:
            logger.warning("skipping sequence %d: %s", idx, exc)
            next_idx = idx + 1
            continue
        # Convergence diagnostic: relative change of the running mean (should fall ~1/n).
        if n_done:
            change = max(
                ((jac[b] - jsum[b] / n_done).norm() / ((n_done + 1) * (jsum[b] / n_done).norm())).item()
                for b in source_blocks
            )
        else:
            change = float("nan")
        for b in source_blocks:
            jsum[b] += jac[b]
        n_done += 1
        next_idx = idx + 1
        logger.info("seq %d/%d  L=%d  n_valid=%d  %.0fs  rel_change_of_mean=%.2e",
                    idx + 1, len(seqs), L, n_valid, time.perf_counter() - t0, change)
        checkpoint()
    checkpoint()
    if n_done == 0:
        raise ValueError("no sequence was long enough to fit on")
    return TrunkLens(
        {b: jsum[b] / n_done for b in source_blocks},
        stream=stream, target_block=target_block, n_prompts=n_done, d=d, estimator=estimator,
        kind="jacobian", num_recycles=trunk.num_recycles,   # the Jacobians were taken at the trunk's setting
    )


# ---------------------------------------------------------------------------
# 3. The lens itself
# ---------------------------------------------------------------------------
class TrunkLens:
    """A per-block linear map into the last block's coordinates, plus the readout method.

    There are two kinds, and they share all the code below:

    * ``kind="identity"`` (the main one in the notebook, built by ``identity_lens``):
      the map is the identity matrix, so the only correction is *centering*
      (see ``transport``). Needs forward passes only.
    * ``kind="jacobian"`` (built by ``fit``): the map is the average Jacobian.
      Kept for comparison; in our runs it did worse than the identity.

    ``means`` (optional) holds the average state vector at each block. When it is
    set, ``transport`` subtracts block ``l``'s average and adds the last block's
    average. ``fit_means`` fills it in.

    ``num_recycles`` is the recycling setting the means were fitted under (``None``
    = ESMFold's default, 4 passes; ``0`` = one pass). The averages depend on it,
    because block 0 of a fourth pass looks nothing like block 0 of a first pass.
    So the lens runs the model at that setting every time it records, and any
    method that takes ``num_recycles`` raises an error if you ask for another one.
    """

    def __init__(self, jacobians, *, stream, target_block, n_prompts, d, estimator="diag",
                 kind="jacobian", means=None, num_recycles=None):
        self.jacobians = {b: J.float() for b, J in jacobians.items()}
        self.source_blocks = sorted(self.jacobians)
        self.stream, self.target_block = stream, target_block
        self.n_prompts, self.d, self.estimator = n_prompts, d, estimator
        self.kind = kind
        self.means = None if means is None else {b: m.float() for b, m in means.items()}
        self.num_recycles = num_recycles

    @property
    def name(self):
        """A label for plots, e.g. 'centered identity lens'."""
        base = "identity lens" if self.kind == "identity" else "Jacobian lens"
        return f"centered {base}" if self.means else base

    def __repr__(self):
        return (f"TrunkLens({self.name}, stream={self.stream!r}, d={self.d}, n_prompts={self.n_prompts}, "
                f"blocks=[{self.source_blocks[0]}..{self.source_blocks[-1]}] "
                f"({len(self.source_blocks)}), target={self.target_block}, "
                f"recycling: {recycles_label(self.num_recycles)})")

    def save(self, path, dtype=torch.float16):
        # Means are saved in float32: they are small, and centering subtracts two
        # similar numbers, so it is worth keeping their precision.
        torch.save(dict(J={b: J.to(dtype) for b, J in self.jacobians.items()}, stream=self.stream,
                        target_block=self.target_block, n_prompts=self.n_prompts, d=self.d,
                        estimator=self.estimator, kind=self.kind, means=self.means,
                        num_recycles=self.num_recycles), path)

    @classmethod
    def load(cls, path):
        c = torch.load(path, map_location="cpu", weights_only=True)
        if "J" not in c:
            raise ValueError(f"{path} is not a saved TrunkLens (a fit() checkpoint?)")
        # .get(...) so that lens files saved by older versions (no kind/means/num_recycles) still load.
        # Those were all fitted with ESMFold's default recycling, i.e. None.
        return cls(c["J"], stream=c["stream"], target_block=c["target_block"],
                   n_prompts=c["n_prompts"], d=c["d"], estimator=c["estimator"],
                   kind=c.get("kind", "jacobian"), means=c.get("means"),
                   num_recycles=c.get("num_recycles"))

    @classmethod
    def merge(cls, lenses):
        """Weighted mean of Jacobian lenses fitted on disjoint sets of sequences.

        The result has no means: call ``fit_means`` on it afterwards if you want centering."""
        first = lenses[0]
        for o in lenses[1:]:
            if (o.source_blocks, o.stream, o.target_block, o.d, o.num_recycles) != (
                first.source_blocks, first.stream, first.target_block, first.d, first.num_recycles):
                raise ValueError("lenses disagree on blocks/stream/target/d/num_recycles")
        n = sum(l.n_prompts for l in lenses)
        merged = {b: sum(l.jacobians[b] * l.n_prompts for l in lenses) / n for b in first.source_blocks}
        return cls(merged, stream=first.stream, target_block=first.target_block, n_prompts=n,
                   d=first.d, estimator=first.estimator, kind=first.kind, num_recycles=first.num_recycles)

    @torch.no_grad()
    def fit_means(self, trunk: ESMFoldTrunk, seqs: Sequence[str], *, crop_len: int | None = None,
                  num_recycles=_UNSET):
        """Average state vector at every lens block (and the last block), over ``seqs``.

        ``num_recycles``: the recycling setting to fit under (``None`` = default 4
        passes, ``0`` = one pass). Leave it out to keep the lens's current setting.
        The lens stores it, and from then on runs the model at that setting.

        Forward passes only, no gradients. For each sequence we average over all
        its positions (all residue pairs for ``pair``), then average those
        per-sequence means, so a long protein doesn't outweigh a short one.

        Why centering matters: each block's state has a large "always there"
        component (the same for every protein and every pair) plus the part that
        carries information about THIS protein. The output head was trained on
        the last block's version of that constant part. Swapping block l's
        constant part for the last block's lets the head read the informative
        part without being thrown off by an offset it has never seen.
        """
        if num_recycles is not _UNSET and num_recycles != self.num_recycles:
            if self.kind == "jacobian":
                warnings.warn(f"this lens's Jacobian matrices were fitted with {recycles_label(self.num_recycles)}, "
                              f"but you are fitting its means with {recycles_label(num_recycles)}. The lens will "
                              f"run at the means' setting; the matrices are then from a different setting.",
                              stacklevel=2)
            self.num_recycles = num_recycles
        blocks = sorted({*self.source_blocks, self.target_block})
        sums = {b: torch.zeros(self.d) for b in blocks}
        n = 0
        for seq in seqs:
            with recycles(trunk, self.num_recycles), \
                 BlockRecorder(trunk.blocks, at=blocks, stream=self.stream) as rec:
                trunk.forward(trunk.encode(seq, max_length=crop_len))
            for b in blocks:
                # [L, d] or [L, L, d]  ->  one d-vector: the mean over positions
                sums[b] += rec.activations[b][0].float().reshape(-1, self.d).mean(0).cpu()
            n += 1
            del rec
        if n == 0:
            raise ValueError("fit_means needs at least one sequence")
        self.means = {b: sums[b] / n for b in blocks}
        return self

    def transport(self, h: torch.Tensor, block: int) -> torch.Tensor:
        """Move a block-``block`` state ``h`` (shape ``[..., d]``) into the last block's coordinates.

        Without means:  ``h @ J.T``  (for the identity lens that is just ``h``).
        With means:     ``(h - mean_block) @ J.T + mean_last``  ("centered").
        The last block itself is returned unchanged.
        """
        if block == self.target_block:
            return h
        Jt = self.jacobians[block].to(h.device, h.dtype).T
        if self.means:
            m_src = self.means[block].to(h.device, h.dtype)
            m_tgt = self.means[self.target_block].to(h.device, h.dtype)
            return (h - m_src) @ Jt + m_tgt
        return h @ Jt

    def check_blocks(self, blocks):
        unknown = [b for b in blocks if b != self.target_block and b not in self.source_blocks]
        if unknown:
            raise ValueError(f"blocks {unknown} are not in this lens; it has: {self.source_blocks}")

    def check_recycles(self, num_recycles=_UNSET):
        """Raise if ``num_recycles`` is not the setting this lens's means were fitted under.

        Centering a one-pass state with four-pass averages (or the reverse) gives
        readouts that look reasonable and are wrong, so this is an error, not a warning."""
        if num_recycles is _UNSET or num_recycles == self.num_recycles:
            return
        raise ValueError(
            f"recycling mismatch: this lens's averages were fitted with num_recycles={self.num_recycles!r} "
            f"({recycles_label(self.num_recycles)}), but you asked for num_recycles={num_recycles!r} "
            f"({recycles_label(num_recycles)}). Build a lens at that setting first, e.g. "
            f"J.identity_lens(trunk, seqs, blocks=..., num_recycles={num_recycles!r}).")

    @torch.no_grad()
    def record(self, trunk: ESMFoldTrunk, seq: str, *, blocks=None, max_len=None, num_recycles=_UNSET):
        """Run the model ONCE on ``seq`` and keep the raw states of ``blocks`` and the last block.

        The model runs at the lens's own recycling setting (``self.num_recycles``),
        whatever the trunk is set to. "Once" means one call: with recycling, the
        trunk inside it still runs several passes, and we keep the last.

        Returns ``(acts, model_output)``; ``acts[block]`` is ``[L, L, d]`` (pair) or ``[L, d]`` (seq)."""
        self.check_recycles(num_recycles)
        if trunk.num_recycles is not None and trunk.num_recycles != self.num_recycles:
            warnings.warn(f"the trunk is set to num_recycles={trunk.num_recycles!r}, but this lens runs at its own "
                          f"setting, num_recycles={self.num_recycles!r} ({recycles_label(self.num_recycles)})",
                          stacklevel=2)
        blocks = list(self.source_blocks if blocks is None else blocks)
        aa = trunk.encode(seq, max_length=max_len)
        with recycles(trunk, self.num_recycles), \
             BlockRecorder(trunk.blocks, at=[*blocks, self.target_block], stream=self.stream) as rec:
            out = trunk.forward(aa)
        acts = {b: rec.activations[b][0].float() for b in {*blocks, self.target_block}}
        return acts, out

    @torch.no_grad()
    def readouts(self, trunk: ESMFoldTrunk, acts, blocks, *, use_lens=True, num_recycles=_UNSET):
        """Decode recorded states with the model's own head: ``{block: logits}`` (on CPU).

        ``use_lens=False`` is the plain "logit lens" baseline: the raw block state
        goes straight into the head, with no transport and no centering.

        If ``acts`` came from somewhere other than ``self.record`` (e.g. ``esmfold_structure_lens``'s
        recorder), pass the setting they were recorded at as ``num_recycles`` and
        a mismatch with this lens's averages raises an error."""
        if use_lens:
            self.check_recycles(num_recycles)
        return {b: trunk.readout(self.stream, self.transport(acts[b], b) if use_lens else acts[b]).float().cpu()
                for b in blocks}

    @torch.no_grad()
    def apply(self, trunk: ESMFoldTrunk, seq: str, *, blocks=None, use_lens=True, max_len=None,
              num_recycles=_UNSET):
        """Run the model on ``seq`` and read out the requested blocks.

        Returns ``(lens_readouts, final_readout, model_output)``:

        * ``lens_readouts[block]``: pair -> ``[L, L, 64]`` distogram logits;
          seq -> ``[L, n_tokens]`` amino-acid logits.
        * ``final_readout``: what the model itself outputs at its last block.
        * ``model_output``: the full model output (includes ``positions`` and ``plddt``).

        ``use_lens=False`` gives the plain "logit lens" baseline.
        ``num_recycles``: optional; if given, must match the lens's setting.
        """
        blocks = list(self.source_blocks if blocks is None else blocks)
        if use_lens:
            self.check_blocks(blocks)
        acts, out = self.record(trunk, seq, blocks=blocks, max_len=max_len, num_recycles=num_recycles)
        lens = self.readouts(trunk, acts, blocks, use_lens=use_lens)
        final = trunk.readout(self.stream, acts[self.target_block]).float().cpu()
        return lens, final, out


@torch.no_grad()
def identity_lens(trunk: ESMFoldTrunk, seqs: Sequence[str], *, blocks: Sequence[int] | None = None,
                  stream: str = "pair", target_block: int | None = None, crop_len: int | None = None,
                  num_recycles=None) -> TrunkLens:
    """Build the centered identity lens: identity matrices + per-block means from ``seqs``.

    This is the main lens in the notebook. It needs only forward passes (one per
    sequence), so it is far cheaper than ``fit``. ``crop_len`` optionally cuts each
    sequence to its first ``crop_len`` residues (only useful to save memory).

    ``num_recycles``: ``None`` (default) = ESMFold's usual 4 passes;
    ``0`` = one pass. The lens keeps this setting and uses it
    every time it runs the model. A one-pass lens is about as cheap to fit as it is
    to use: each forward pass runs the trunk once instead of four times.
    """
    if stream not in STREAMS:
        raise ValueError(f"stream must be one of {STREAMS}")
    blocks, target_block = _check_blocks(blocks, target_block, trunk.n_blocks)
    d = trunk.dims[stream]
    lens = TrunkLens({b: torch.eye(d) for b in blocks}, stream=stream, target_block=target_block,
                     n_prompts=0, d=d, estimator="none", kind="identity", num_recycles=num_recycles)
    return lens.fit_means(trunk, seqs, crop_len=crop_len)


# ---------------------------------------------------------------------------
# 4. Turning readouts into numbers a structural biologist can use
# ---------------------------------------------------------------------------
def disto_edges(device=None):
    return torch.linspace(DISTO_MIN, DISTO_MAX, DISTO_BINS - 1, device=device)


def disto_centers(device=None):
    e = disto_edges(device)
    w = e[1] - e[0]
    return torch.cat([e[:1] - w / 2, (e[:-1] + e[1:]) / 2, e[-1:] + w / 2])


def expected_distance(logits: torch.Tensor) -> torch.Tensor:
    """Distogram logits ``[..., 64]`` -> expected CB-CB distance in angstroms."""
    return (logits.softmax(-1) * disto_centers(logits.device)).sum(-1)


def contact_prob(logits: torch.Tensor, thresh: float = 8.0) -> torch.Tensor:
    """P(CB-CB distance < ``thresh``) from distogram logits (bins whose upper edge <= thresh)."""
    e = disto_edges(logits.device)
    mask = torch.cat([e <= thresh, torch.zeros(1, dtype=torch.bool, device=logits.device)])
    return logits.softmax(-1)[..., mask].sum(-1)


def cb_distance_map(positions: torch.Tensor) -> torch.Tensor:
    """Predicted structure (``out.positions[-1][0]``, ``[L, 14, 3]``) -> CB distance map ``[L, L]``.

    Uses the same virtual-CB construction the model uses for its own distogram."""
    N, CA, C = positions[:, 0], positions[:, 1], positions[:, 2]
    b, c = CA - N, C - CA
    a = torch.cross(b, c, dim=-1)
    CB = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
    return (CB[:, None] - CB[None, :]).pow(2).sum(-1).sqrt()


def _read_residue_coords(pdb: str, chain: str | None, which: str):
    """Residue coordinates + one-letter codes from a PDB or mmCIF path/text. ``which``: 'cb' (CA for Gly) or 'ca'.

    ``chain`` is the author chain ID (the letter you see in PyMOL). Only residues with all
    three backbone atoms N, CA and C count. (Asking only for an atom named "CA" would read a calcium ion, whose one atom is also
    called CA, as an extra residue.)"""
    import io
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1

    text = open(pdb).read() if os.path.exists(pdb) else pdb
    parser = MMCIFParser(QUIET=True) if text.lstrip().startswith("data_") else PDBParser(QUIET=True)
    structure = parser.get_structure("s", io.StringIO(text))
    model = structure[0]
    ch = model[chain] if chain else next(iter(model))
    coords, letters = [], []
    for res in ch:
        if res.id[0] == "W" or not all(a in res for a in ("N", "CA", "C")):  # water, ions, ligands
            continue
        atom = res["CB"] if (which == "cb" and "CB" in res) else res["CA"]
        coords.append(torch.tensor(atom.coord, dtype=torch.float32))
        letters.append(seq1(res.get_resname()) or "X")
    return torch.stack(coords), "".join(letters)


def _onto_query(xyz: torch.Tensor, crystal_seq: str, query_seq: str) -> torch.Tensor:
    """Place crystal coordinates at the matching positions of ``query_seq`` (global alignment); nan elsewhere."""
    from Bio import Align

    aligner = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                                    open_gap_score=-3, extend_gap_score=-0.5)
    aln = aligner.align(query_seq.upper(), crystal_seq)[0]
    full = torch.full((len(query_seq), 3), float("nan"))
    for (q0, q1), (c0, c1) in zip(*aln.aligned, strict=True):  # blocks of aligned residues
        full[q0:q1] = xyz[c0:c1]
    return full


def cb_distance_map_from_pdb(pdb: str, chain: str | None = None, query_seq: str | None = None):
    """CB distance map (CA for glycine) from a PDB file path or text, in angstroms.

    Returns ``(dist, crystal_sequence)``.

    Crystal structures rarely contain every residue of the sequence you folded (disordered ends, tags,
    modified residues such as GFP's chromophore). So pass ``query_seq``: the crystal sequence is aligned to
    it and ``dist`` is ``[len(query_seq), len(query_seq)]`` with ``nan`` wherever a residue has no
    coordinates. The metrics below skip ``nan`` pairs. Without ``query_seq`` you get the crystal's own
    residues in order. Needs biopython."""
    xyz, crystal_seq = _read_residue_coords(pdb, chain, "cb")
    if query_seq is not None:
        xyz = _onto_query(xyz, crystal_seq, query_seq)
    return (xyz[:, None] - xyz[None, :]).pow(2).sum(-1).sqrt(), crystal_seq


def ca_rmsd(pdb_a: str, pdb_b: str, query_seq: str, chain_a=None, chain_b=None):
    """CA RMSD (angstroms) between two structures after optimal superposition.

    Both are mapped onto ``query_seq`` by sequence alignment, and only residues present in BOTH are used.
    Returns ``(rmsd, n_residues_used)``. This is a global RMSD: a flexible tail or a shifted domain can
    dominate it, so look at the structures too (and see ``cb_distance_map`` based metrics for an
    alignment-free view)."""
    A = _onto_query(*_read_residue_coords(pdb_a, chain_a, "ca"), query_seq)
    B = _onto_query(*_read_residue_coords(pdb_b, chain_b, "ca"), query_seq)
    ok = torch.isfinite(A).all(1) & torch.isfinite(B).all(1)
    A, B = A[ok].double(), B[ok].double()
    A0, B0 = A - A.mean(0), B - B.mean(0)
    U, S, Vt = torch.linalg.svd(A0.T @ B0)          # Kabsch: best rotation of A onto B
    d = torch.sign(torch.det(U @ Vt))
    R = U @ torch.diag(torch.tensor([1.0, 1.0, d], dtype=torch.double)) @ Vt
    return ((A0 @ R - B0).pow(2).sum(1).mean().sqrt().item()), int(ok.sum())


def save_pdb(trunk, seq: str, path: str):
    """Fold ``seq`` with ESMFold and write a PDB file. Returns the mean pLDDT confidence (B-factor column).

    Open the file in PyMOL (``spectrum b``) or ChimeraX (``color bfactor``) to colour by confidence."""
    with torch.no_grad():
        text = trunk.model.infer_pdb(seq)
    with open(path, "w") as f:
        f.write(text)
    b = [float(line[60:66]) for line in text.splitlines() if line.startswith("ATOM") and line[12:16].strip() == "CA"]
    return sum(b) / len(b)


def contact_precision(prob, dist, *, min_sep=24, top=None, thresh=8.0):
    """Of the ``top`` (default L/5) most confident long-range pairs, the fraction truly < ``thresh`` A apart."""
    L = prob.shape[0]
    top = max(1, L // 5) if top is None else top
    iu, ju = torch.triu_indices(L, L, offset=min_sep)
    if len(iu) == 0:
        return float("nan")
    ok = torch.isfinite(dist[iu, ju])  # pairs with no coordinates (nan) are skipped
    iu, ju = iu[ok], ju[ok]
    if len(iu) == 0:
        return float("nan")
    order = prob[iu, ju].argsort(descending=True)[:top]
    return (dist[iu[order], ju[order]] < thresh).float().mean().item()


def contacts_per_residue(prob, *, min_sep=24):
    """Sum of predicted contact probabilities over long-range pairs, per residue.

    A reference-free "how much structure does this readout see?" number: a folded protein has
    roughly 1 or more long-range contacts per residue, a scrambled or disordered one far fewer."""
    L = prob.shape[0]
    iu, ju = torch.triu_indices(L, L, offset=min_sep)
    return prob[iu, ju].sum().item() / L


def kl_to_final(lens_logits, final_logits):
    """Mean KL( final || lens ) over residue pairs i<j: how far a lens readout is from what the model finally says."""
    p = final_logits.softmax(-1)
    kl = (p * (final_logits.log_softmax(-1) - lens_logits.log_softmax(-1))).sum(-1)
    L = kl.shape[0]
    iu, ju = torch.triu_indices(L, L, offset=1)
    return kl[iu, ju].mean().item()


def long_range_contacts(dist, *, min_sep=24, thresh=8.0):
    """How many residue pairs at least ``min_sep`` apart in sequence are closer than ``thresh`` A.

    ``dist`` is a CB distance map (from the model's structure or a crystal). Pairs with
    no coordinates (nan) are skipped. This is the size of the "answer key" that
    long-range precision is scored against."""
    L = dist.shape[0]
    iu, ju = torch.triu_indices(L, L, offset=min_sep)
    d = dist[iu, ju]
    return int(((d < thresh) & torch.isfinite(d)).sum())


def precision_ceiling(dist, *, min_sep=24, thresh=8.0, top=None):
    """The best long-range precision ANY readout could get against ``dist``.

    ``contact_precision`` looks at the top L/5 pairs. If the reference only has, say,
    5 long-range contacts and L/5 = 20, then even a perfect readout scores 5/20 = 0.25.
    So a protein whose ceiling is below your threshold (0.8) can never "commit", no
    matter what the model does inside. Worth checking before reading anything into a
    late commit block."""
    L = dist.shape[0]
    top = max(1, L // 5) if top is None else top
    return min(1.0, long_range_contacts(dist, min_sep=min_sep, thresh=thresh) / top)


def mean_plddt(model_output) -> float:
    """Mean pLDDT (0-1) over residues, read from a model output.

    ESMFold reports pLDDT per atom (37 atom slots per residue); slot 1 is the CA atom,
    which is the number ``save_pdb`` averages from the PDB's B-factor column. Reading it
    here saves folding the protein a second time just to get its confidence."""
    return model_output["plddt"][0, :, 1].float().mean().item()


def commit_block(blocks, prec, *, thresh=0.8):
    """First block from which precision stays >= ``thresh`` at every later block, or None if never."""
    for i, b in enumerate(blocks):
        if all(p >= thresh for p in prec[i:]):
            return b
    return None


def scan_blocks(trunk, lens: TrunkLens, seq, *, ref_dist=None, blocks=None, thresh=8.0, min_sep=24,
                num_recycles=_UNSET):
    """Read out many blocks and score them, for the lens and for the plain logit lens.

    ``ref_dist``: a true CB distance map (e.g. from ``cb_distance_map_from_pdb``). If omitted, the model's
    own final predicted structure is the reference.

    Runs the model once. Besides the per-block curves, the result also holds numbers
    about the protein itself: ``L``, ``plddt``, ``n_lr_contacts`` (long-range contacts
    in the reference) and ``prec_ceiling`` (see ``precision_ceiling``).
    Per-block keys end in ``_lens`` (the lens) or ``_logit`` (the plain logit lens).

    Recycling: the model runs at the lens's setting, and the result records it as
    ``num_recycles``. Pass ``num_recycles=`` to say which setting you mean; if the
    lens was fitted under another one, this raises instead of quietly mixing them.
    With one pass, the reference structure and ``plddt`` are the one-pass ones too.

    When you supply ``ref_dist`` (a crystal structure), every protein is ALSO scored
    against the model's own final structure, from the same forward pass, in keys
    ending ``_own`` (``prec_lens_own``, ``n_lr_contacts_own``, ``prec_ceiling_own``,
    ...). That way the two answer keys can be compared for the same readouts.
    """
    assert lens.stream == "pair", "scan_blocks scores distograms (pair stream)"
    lens.check_recycles(num_recycles)
    blocks = list(lens.source_blocks if blocks is None else blocks)
    lens.check_blocks(blocks)
    acts, out = lens.record(trunk, seq, blocks=blocks)
    final = trunk.readout(lens.stream, acts[lens.target_block]).float().cpu()
    own_dist = cb_distance_map(out["positions"][-1][0].float().cpu())
    if ref_dist is None:
        ref_dist, own_dist = own_dist, None
        ref_name = "model's final structure"
    else:
        ref_name = "supplied reference"
    final_prob = contact_prob(final, thresh)
    res = dict(blocks=blocks, ref=ref_name, lens_name=lens.name, L=final.shape[0],
               num_recycles=lens.num_recycles,
               plddt=mean_plddt(out),
               n_lr_contacts=long_range_contacts(ref_dist, min_sep=min_sep, thresh=thresh),
               prec_ceiling=precision_ceiling(ref_dist, min_sep=min_sep, thresh=thresh),
               final_precision=contact_precision(final_prob, ref_dist, min_sep=min_sep),
               final_cpr=contacts_per_residue(final_prob, min_sep=min_sep))
    if own_dist is not None:
        res.update(n_lr_contacts_own=long_range_contacts(own_dist, min_sep=min_sep, thresh=thresh),
                   prec_ceiling_own=precision_ceiling(own_dist, min_sep=min_sep, thresh=thresh),
                   final_precision_own=contact_precision(final_prob, own_dist, min_sep=min_sep))
    for tag, use_lens in (("lens", True), ("logit", False)):
        readouts = lens.readouts(trunk, acts, blocks, use_lens=use_lens)
        res[f"kl_{tag}"] = [kl_to_final(readouts[b], final) for b in blocks]
        probs = [contact_prob(readouts[b], thresh) for b in blocks]
        res[f"prec_{tag}"] = [contact_precision(p, ref_dist, min_sep=min_sep) for p in probs]
        if own_dist is not None:
            res[f"prec_{tag}_own"] = [contact_precision(p, own_dist, min_sep=min_sep) for p in probs]
        res[f"cpr_{tag}"] = [contacts_per_residue(p, min_sep=min_sep) for p in probs]
        del readouts, probs
    return res


def check_distogram_bins(trunk, seq, thresh_A=20.0):
    """Sanity-check the assumed bin edges against the model itself.

    Compares the expected distance from the model's own final distogram with the CB distances of the
    structure it predicts. If the bin constants were wrong you would see a large systematic offset.
    """
    with torch.no_grad():
        out = trunk.forward(trunk.encode(seq))
    exp = expected_distance(out["distogram_logits"][0].float().cpu())
    ref = cb_distance_map(out["positions"][-1][0].float().cpu())
    L = ref.shape[0]
    iu, ju = torch.triu_indices(L, L, offset=1)
    m = ref[iu, ju] < thresh_A
    e, r = exp[iu, ju][m], ref[iu, ju][m]
    corr = torch.corrcoef(torch.stack([e, r]))[0, 1].item()
    return dict(n_pairs=int(m.sum()), mean_abs_diff_A=(e - r).abs().mean().item(),
                mean_signed_diff_A=(e - r).mean().item(), pearson=corr)


def aa_labels():
    """Letters for the sequence-stream readout (first 21 entries = 20 amino acids + X, AlphaFold order)."""
    return list(residue_constants.restypes_with_x)


def top_aa(logits: torch.Tensor):
    """Seq-stream logits ``[L, V]`` -> (letters, probabilities) of the top-1 prediction per residue."""
    p = logits.softmax(-1)
    conf, idx = p.max(-1)
    labels = aa_labels()
    return [labels[i] if i < len(labels) else "?" for i in idx.tolist()], conf.tolist()


# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------
def plot_scan(scan, title=None):
    """Three panels vs block depth: (1) closeness to the model's final distogram (KL, lower = closer),
    (2) long-range contact precision against the reference (higher = better), (3) how many long-range
    contacts per residue the readout predicts (needs no reference)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
    b = scan["blocks"]
    for a_, key, yl, tt in (
        (ax[0], "kl", "KL(final || lens)", "distance from the model's final answer"),
        (ax[1], "prec", "long-range contact precision", f"vs {scan['ref']}"),
        (ax[2], "cpr", "long-range contacts per residue", "how much structure is visible"),
    ):
        a_.plot(b, scan[f"{key}_lens"], "o-", label=scan.get("lens_name", "lens"))
        a_.plot(b, scan[f"{key}_logit"], "s--", label="plain logit lens")
        a_.set(xlabel="trunk block", ylabel=yl, title=tt)
    ax[1].axhline(scan["final_precision"], color="k", ls=":", label="model's final output")
    ax[1].set_ylim(-0.02, 1.02)
    ax[2].axhline(scan["final_cpr"], color="k", ls=":", label="model's final output")
    ax[0].legend()
    ax[1].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_compare(scans: dict, key="cpr", lens_kind="lens", ylabel=None):
    """Overlay one metric for several sequences, e.g. ``plot_compare({'GFP': s1, 'scrambled': s2})``."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for name, sc in scans.items():
        ax.plot(sc["blocks"], sc[f"{key}_{lens_kind}"], "o-", label=name)
    ax.set(xlabel="trunk block", ylabel=ylabel or key, title=f"{key} ({lens_kind})")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_maps(trunk, lens, seq, blocks, *, ref_dist=None, thresh=8.0, use_lens=True):
    """Contact-map gallery. Upper triangle: lens-predicted P(contact). Lower triangle: reference contacts."""
    import matplotlib.pyplot as plt
    import numpy as np

    blocks = list(blocks)
    readouts, final, out = lens.apply(trunk, seq, blocks=blocks, use_lens=use_lens)
    if ref_dist is None:
        ref_dist = cb_distance_map(out["positions"][-1][0].float().cpu())
    ref = (ref_dist < thresh).numpy().astype(float)
    cols = [*blocks, "final"]
    fig, axes = plt.subplots(1, len(cols), figsize=(2.6 * len(cols), 2.9), squeeze=False)
    L = ref.shape[0]
    up, lo = np.triu(np.ones((L, L)), 1) > 0, np.tril(np.ones((L, L)), -1) > 0
    for ax, c in zip(axes[0], cols, strict=True):
        logits = final if c == "final" else readouts[c]
        pr = contact_prob(logits, thresh).numpy()
        ax.imshow(np.ma.masked_where(~up, pr), cmap="Blues", vmin=0, vmax=1)
        ax.imshow(np.ma.masked_where(~lo, ref), cmap="Greys", vmin=0, vmax=1.4)
        ax.set_title(f"block {c}" if c != "final" else "model final", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Getting proteins: a random UniProt sample that keeps names
# ---------------------------------------------------------------------------
def random_crops(seqs: Sequence[str], crop_len: int, n: int, seed: int = 0):
    """Pick ``n`` sequences at random and take a random window of ``crop_len`` residues from each."""
    import random

    rng = random.Random(seed)
    pool = [s.upper() for s in seqs if len(s) >= crop_len]
    rng.shuffle(pool)
    out = []
    for s in pool[:n]:
        start = rng.randrange(0, len(s) - crop_len + 1)
        out.append(s[start : start + crop_len])
    return out


UNIPROT = "https://rest.uniprot.org/uniprotkb"
DEFAULT_QUERY = "(reviewed:true) AND (length:[80 TO 220])"


def _uniprot_get(url, params, *, tries=3):
    """GET a UniProt REST URL and return the text. Retries a couple of times (UniProt is sometimes busy)."""
    import gzip
    import urllib.parse
    import urllib.request

    full = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            raw = urllib.request.urlopen(full, timeout=120).read()
            break
        except OSError as exc:  # network errors (URLError, timeouts) are OSErrors
            if attempt == tries - 1:
                raise
            logger.warning("UniProt request failed (%s); retrying", exc)
            time.sleep(3 * (attempt + 1))
    if raw[:2] == b"\x1f\x8b":  # gzip magic number: we asked for a compressed download
        raw = gzip.decompress(raw)
    return raw.decode()


def fetch_uniprot_accessions(query: str = DEFAULT_QUERY):
    """EVERY accession matching ``query`` (one short line each, so even ~100,000 is a small download).

    Getting the full list first is what makes the sample truly random: the search
    endpoint only ever returns the first results in UniProt's own order, which is
    why the old download was all-human and alphabetical."""
    text = _uniprot_get(f"{UNIPROT}/stream", {"query": query, "format": "list", "compressed": "true"})
    return sorted({line.strip() for line in text.splitlines() if line.strip()})


def parse_uniprot_tsv(text: str, *, trim_signal: bool = False):
    """Parse the TSV that ``fetch_uniprot_entries`` asks for into a list of dicts.

    Columns, in the order requested: accession, entry name, protein names, organism,
    length, signal peptide, sequence. With ``trim_signal=True``, an annotated signal
    peptide (e.g. ``SIGNAL 1..18``) is cut off, since it isn't part of the mature,
    folded protein."""
    import re

    rows = []
    lines = text.splitlines()
    for line in lines[1:]:  # first line is the header
        if not line.strip():
            continue
        acc, entry, pname, org, length, signal, seq = (line.split("\t") + [""] * 7)[:7]
        trimmed = 0
        if trim_signal:
            m = re.search(r"SIGNAL\s+<?1\.\.>?(\d+)", signal)  # only signals that start at residue 1
            if m:
                trimmed = int(m.group(1))
                seq = seq[trimmed:]
        rows.append(dict(accession=acc, entry_name=entry, name=pname, organism=org,
                         sequence=seq, length=len(seq), signal_trimmed=trimmed))
    return rows


def fetch_uniprot_entries(accessions: Sequence[str], *, trim_signal: bool = False, batch: int = 100):
    """Sequence + names for specific accessions, returned in the order you gave them.

    Each entry is a dict: accession, entry_name, name, organism, sequence, length,
    signal_trimmed (how many residues were cut; 0 if none)."""
    accessions = [a.strip() for a in accessions if a.strip()]
    found = {}
    for i in range(0, len(accessions), batch):
        chunk = accessions[i : i + batch]
        query = " OR ".join(f"(accession:{a})" for a in chunk)
        text = _uniprot_get(f"{UNIPROT}/search", {
            "query": query, "format": "tsv", "size": 500,
            "fields": "accession,id,protein_name,organism_name,length,ft_signal,sequence"})
        for row in parse_uniprot_tsv(text, trim_signal=trim_signal):
            found[row["accession"]] = row
    missing = [a for a in accessions if a not in found]
    if missing:
        logger.warning("not found in UniProt (check the accession): %s", missing)
    return [found[a] for a in accessions if a in found]


def random_uniprot_sample(n: int, *, query: str = DEFAULT_QUERY, seed: int = 0, exclude=(),
                          trim_signal: bool = False):
    """``n`` entries drawn uniformly at random (fixed ``seed``) from everything matching ``query``.

    The same seed gives the same proteins as long as UniProt hasn't released a new
    version in between (it does every couple of months), so save the accessions
    (the commit-block cell writes them to a CSV) if you want to re-run the exact set.
    ``exclude``: accessions to leave out, e.g. ones you already used."""
    import random

    pool = [a for a in fetch_uniprot_accessions(query) if a not in set(exclude)]
    if n > len(pool):
        raise ValueError(f"asked for {n} proteins but only {len(pool)} match {query!r}")
    picked = random.Random(seed).sample(pool, n)
    logger.info("sampled %d of %d entries matching %s", n, len(pool), query)
    return fetch_uniprot_entries(picked, trim_signal=trim_signal)