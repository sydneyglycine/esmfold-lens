# Copyright (c) 2026 sydneyglycine
# SPDX-License-Identifier: MIT
"""Structures from intermediate blocks of ESMFold's folding trunk.

The idea
--------
The pair lens in ``esmfold_jlens`` reads block ``l`` out through the model's
*distogram* head, so it gives a distance map. Here we hand block ``l``'s state
to the model's *structure module* instead, the part that turns the trunk's
output into 3D coordinates, and write the result as a PDB. Doing that for a
series of blocks gives a series of structures you can step through in PyMOL or
ChimeraX.

What the structure module needs (read from transformers' modeling_esmfold.py)
------------------------------------------------------------------------------
At the end of the trunk, ESMFold calls::

    structure_module({"single": trunk2sm_s(s), "pair": trunk2sm_z(z)}, aatype, mask)

where ``s`` is the sequence stream (one 1024-number vector per residue) and
``z`` is the pair stream (one 128-number vector per residue pair).
``trunk2sm_s`` and ``trunk2sm_z`` are two small linear layers that resize them
(to 384 and 128). So the structure module needs BOTH streams, which is why we
record both here. The pair stream says how residues sit relative to each other;
the per-residue stream is what the structure module uses to place each
residue's own frame and to predict its side-chain angles. pLDDT is then read
from the structure module's last internal state by the model's ``lddt_head``.

What a readout here is, and what it is NOT
-------------------------------------------
* The structure module was only ever trained on the LAST block's output. An
  intermediate readout is "what the structure module builds when handed an
  unfinished state". It is NOT the model's partial fold in any physical sense:
  the trunk does not build a structure block by block, and nothing forces the
  intermediate coordinates to mean anything.
* pLDDT on an intermediate readout is not calibrated. The confidence head was
  trained on final states too, so treat it as one more readout, not as how
  much to trust the structure.
* Centering (same idea as the pair lens): subtract the average state at block
  ``l`` and add the average state at the last block, for each stream. Whether
  centering the sequence stream helps or hurts is an empirical question;
  ``block_structures(..., center=...)`` lets you compare "both", "pair", "seq"
  and "none". Note that the structure module LayerNorms both inputs right after
  the two linear layers, which already removes some offset and scale, so
  uncentered readouts may be less broken here than they were for the distogram.

Recycling (worth knowing)
-------------------------
ESMFold runs the trunk several times (4 passes by default), and each pass
starts from the previous pass's final states AND a distance map of the
previous pass's structure. So in the last pass, block 0 already carries the
previous pass's answer. To watch a structure appear from the language model's
features alone, use ``num_recycles=0`` (one pass), which is this module's
default. The means must be fitted with the same setting, so ``StructureLens``
remembers it and uses it every time it runs the model.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import contextmanager

import torch
from transformers.models.esm.modeling_esmfold import categorical_lddt
from transformers.models.esm.openfold_utils import make_atom14_masks

import esmfold_jlens as J

CENTER_MODES = ("both", "pair", "seq", "none")


@contextmanager
def _recycles(trunk: J.ESMFoldTrunk, n):
    """Temporarily run the model with ``n`` recycles (0 = a single pass)."""
    old = trunk.num_recycles
    trunk.num_recycles = n
    try:
        yield
    finally:
        trunk.num_recycles = old


@torch.no_grad()
def record_both(trunk: J.ESMFoldTrunk, seq: str, blocks: Sequence[int], num_recycles=0):
    """Run the model ONCE and keep both streams at ``blocks``.

    Two ``BlockRecorder``s on the same blocks, one per stream. Each one's hook
    only reads the block's output, so they don't interfere. Returns
    ``(acts, out, aa)`` with ``acts["seq"][b]`` = ``[L, 1024]`` and
    ``acts["pair"][b]`` = ``[L, L, 128]`` (on the model's device, float32).
    """
    blocks = sorted(set(blocks))
    aa = trunk.encode(seq)
    with _recycles(trunk, num_recycles), \
         J.BlockRecorder(trunk.blocks, at=blocks, stream="seq") as rs, \
         J.BlockRecorder(trunk.blocks, at=blocks, stream="pair") as rp:
        out = trunk.forward(aa)
    acts = {"seq": {b: rs.activations[b][0].float() for b in blocks},
            "pair": {b: rp.activations[b][0].float() for b in blocks}}
    return acts, out, aa


class StructureLens:
    """Per-block average states of BOTH streams, used to center them before the structure module.

    ``means[stream][block]`` is one vector (1024 numbers for ``seq``, 128 for
    ``pair``): the average over every residue (or residue pair) of every
    protein in the mean set. Same recipe as ``TrunkLens.fit_means``, with the
    identity matrix, done for both streams in one forward pass per protein.
    """

    def __init__(self, blocks, target_block, num_recycles=0, means=None, n_prompts=0):
        self.blocks = sorted(blocks)
        self.target_block = target_block
        self.num_recycles = num_recycles
        self.means = means
        self.n_prompts = n_prompts

    def __repr__(self):
        return (f"StructureLens(blocks={self.blocks}, target={self.target_block}, "
                f"num_recycles={self.num_recycles}, fitted on {self.n_prompts} proteins)")

    @classmethod
    @torch.no_grad()
    def fit(cls, trunk: J.ESMFoldTrunk, seqs: Sequence[str], *, blocks: Sequence[int],
            num_recycles=0, crop_len: int | None = None):
        target = trunk.n_blocks - 1
        all_blocks = sorted({*(b % trunk.n_blocks for b in blocks), target})
        sums = {s: {b: torch.zeros(trunk.dims[s]) for b in all_blocks} for s in ("seq", "pair")}
        n = 0
        for seq in seqs:
            acts, _, _ = record_both(trunk, seq[:crop_len] if crop_len else seq, all_blocks, num_recycles)
            for s in ("seq", "pair"):
                for b in all_blocks:
                    # [L, d] or [L, L, d] -> mean over positions; then each protein counts once
                    sums[s][b] += acts[s][b].reshape(-1, trunk.dims[s]).mean(0).cpu()
            n += 1
            del acts
        if n == 0:
            raise ValueError("StructureLens.fit needs at least one sequence")
        means = {s: {b: v / n for b, v in sums[s].items()} for s in sums}
        return cls([b for b in all_blocks if b != target], target, num_recycles, means, n)

    def save(self, path):
        torch.save(dict(blocks=self.blocks, target_block=self.target_block, num_recycles=self.num_recycles,
                        means=self.means, n_prompts=self.n_prompts), path)

    @classmethod
    def load(cls, path):
        c = torch.load(path, map_location="cpu", weights_only=True)
        return cls(c["blocks"], c["target_block"], c["num_recycles"], c["means"], c["n_prompts"])

    def center(self, stream: str, h: torch.Tensor, block: int) -> torch.Tensor:
        """``h - mean[block] + mean[last]``: swap block ``block``'s "always there" part for the last block's."""
        if block == self.target_block:
            return h
        m = self.means[stream]
        return h - m[block].to(h.device) + m[self.target_block].to(h.device)


@torch.no_grad()
def structure_from_state(trunk: J.ESMFoldTrunk, s: torch.Tensor, z: torch.Tensor, aa: torch.Tensor):
    """Run ESMFold's structure module (and pLDDT head) on a given seq state ``s`` [L,1024] and pair state ``z`` [L,L,128].

    This repeats the last few steps of ``EsmForProteinFolding.forward``, starting
    from our states instead of the last block's. Returns
    ``(pdb_text, mean_plddt, plddt_per_residue, atom14_positions)``.
    """
    model, tk = trunk.model, trunk.model.trunk
    L = aa.shape[1]
    mask = torch.ones_like(aa)
    st = tk.structure_module({"single": tk.trunk2sm_s(s[None]), "pair": tk.trunk2sm_z(z[None])},
                             aa, mask.float())
    o = {"positions": st["positions"], "aatype": aa,
         "residue_index": torch.arange(L, device=aa.device)[None]}
    make_atom14_masks(o)       # which of the 14/37 atom slots exist for each residue type (needed to write the PDB)
    lddt = model.lddt_head(st["states"]).reshape(st["states"].shape[0], 1, L, -1, model.lddt_bins)
    o["plddt"] = categorical_lddt(lddt[-1], bins=model.lddt_bins)       # [1, L, 37]; slot 1 is CA
    pdb = model.output_to_pdb(o)[0]
    plddt_res = o["plddt"][0, :, 1].float().cpu()
    return pdb, plddt_res.mean().item(), plddt_res, st["positions"][-1][0].float().cpu()


def _kabsch(A: torch.Tensor, B: torch.Tensor):
    """Rotation R and centroids so that ``(X - a0) @ R + b0`` puts A's frame onto B's (least squares on matched points)."""
    A, B = A.double(), B.double()
    a0, b0 = A.mean(0), B.mean(0)
    U, _, Vt = torch.linalg.svd((A - a0).T @ (B - b0))
    d = torch.sign(torch.det(U @ Vt))
    R = U @ torch.diag(torch.tensor([1.0, 1.0, d], dtype=torch.double)) @ Vt
    return R, a0, b0


def _ca_coords(pdb_text: str) -> torch.Tensor:
    return torch.tensor([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in pdb_text.splitlines()
                         if l.startswith("ATOM") and l[12:16].strip() == "CA"])


def _transform_pdb(pdb_text: str, R, a0, b0) -> list[str]:
    """ATOM/TER lines of ``pdb_text`` with coordinates moved by the given superposition."""
    lines = []
    for l in pdb_text.splitlines():
        if l.startswith("ATOM"):
            x = torch.tensor([float(l[30:38]), float(l[38:46]), float(l[46:54])], dtype=torch.double)
            x = (x - a0) @ R + b0
            l = f"{l[:30]}{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{l[54:]}"
            lines.append(l)
        elif l.startswith("TER"):
            lines.append(l)
    return lines


def block_structures(trunk: J.ESMFoldTrunk, slens: StructureLens, seq: str, *, blocks=None, name="protein",
                     out_dir="block_structures", center="both", crystal_pdb: str | None = None):
    """One PDB per block (plus the last block and the normal ESMFold fold), with pLDDT and CA RMSDs.

    Files (in ``out_dir``), named so they sort by block:

    * ``{name}_esmfold.pdb``: the ordinary ESMFold prediction (default recycles), the reference.
    * ``{name}_block00.pdb`` ... ``{name}_block47.pdb``: the structure module's output from each block.
      The last one (block 47, uncentered) is the final pass's own structure: a plumbing check.
    * ``{name}_series.pdb``: all of the block structures as MODELs in one file, superposed on the
      ESMFold reference, so they play as a movie (PyMOL: one object with states;
      ChimeraX: ``open`` then ``mseries slider #1``).

    The B-factor column holds each readout's own pLDDT (0-1). For intermediate blocks it is
    not calibrated (see module docstring).

    Args:
        center: "both" (default), "pair", "seq" or "none": which streams get centered.
        crystal_pdb: optional PDB text or path of a real structure, for an extra RMSD column.

    Returns a list of dicts, one per block: block, plddt, rmsd_vs_esmfold, rmsd_vs_last_block,
    (rmsd_vs_crystal), file.
    """
    if center not in CENTER_MODES:
        raise ValueError(f"center must be one of {CENTER_MODES}")
    blocks = sorted(set(slens.blocks if blocks is None else blocks) | {slens.target_block})
    unknown = [b for b in blocks if b not in slens.means["seq"]]
    if unknown:
        raise ValueError(f"blocks {unknown} have no means in this StructureLens; it has {slens.blocks}")
    os.makedirs(out_dir, exist_ok=True)

    # The reference: what ESMFold normally outputs for this sequence.
    ref_path = os.path.join(out_dir, f"{name}_esmfold.pdb")
    with _recycles(trunk, None):
        J.save_pdb(trunk, seq, ref_path)
    ref_ca = _ca_coords(open(ref_path).read())

    acts, out, aa = record_both(trunk, seq, blocks, slens.num_recycles)
    last_path = os.path.join(out_dir, f"{name}_block{slens.target_block:02d}.pdb")

    rows, series = [], []
    for b in blocks:
        s = slens.center("seq", acts["seq"][b], b) if center in ("both", "seq") else acts["seq"][b]
        z = slens.center("pair", acts["pair"][b], b) if center in ("both", "pair") else acts["pair"][b]
        pdb, plddt, _, _ = structure_from_state(trunk, s, z, aa)
        path = os.path.join(out_dir, f"{name}_block{b:02d}.pdb")
        with open(path, "w") as f:
            f.write(pdb)
        row = dict(block=b, plddt=round(plddt, 3),
                   rmsd_vs_esmfold=round(J.ca_rmsd(path, ref_path, seq)[0], 2), file=path)
        rows.append(row)
        # Superpose on the ESMFold reference for the movie file (CA atoms, same residues, no alignment needed).
        series.append((b, _transform_pdb(pdb, *_kabsch(_ca_coords(pdb), ref_ca))))
        del s, z
    for row in rows:      # needs the last block's file, which is written last
        row["rmsd_vs_last_block"] = round(J.ca_rmsd(row["file"], last_path, seq)[0], 2)
        if crystal_pdb is not None:
            row["rmsd_vs_crystal"] = round(J.ca_rmsd(row["file"], crystal_pdb, seq)[0], 2)

    with open(os.path.join(out_dir, f"{name}_series.pdb"), "w") as f:
        for i, (b, lines) in enumerate(series, start=1):
            f.write(f"MODEL     {i:4d}\nREMARK   block {b}\n" + "\n".join(lines) + "\nENDMDL\n")
        f.write("END\n")
    del acts
    return rows
