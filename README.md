# ESMFold lens

Watch what ESMFold's folding trunk "knows" at each of its 48 blocks, using the model's own decoders.

<img src="figures/Ubfold_cropped.gif" width="400" alt="Ubiquitin read out of each trunk block, animated">


![T4 lysozyme read out of each trunk block](figures/t4l_blocks.png)

*Above: ESMFold predicts the structure of ubiquitin. Below: T4 lysozyme, one pass of the trunk. Each panel is the structure module's output when handed the (centered) state of one block, drawn as a CA trace and superposed on the last block's structure; the number is the CA RMSD to it. An animated version is in [figures/T4lysfold_cropped.gif](figures/T4lysfold_cropped.gif). Animations made in UCSF ChimeraX (Meng et al. 2023, Protein Science 32:e4792); the per-block panel grid drawn with matplotlib (Hunter 2007, Computing in Science & Engineering 9(3):90-95).*

## What this is

ESMFold turns a sequence into a structure in three stages: the ESM-2 language model, a folding trunk of 48 blocks that keeps rewriting a state for every residue and every pair of residues, and a structure module that turns the trunk's final state into 3D coordinates.

Interpretability work on language models uses a *logit lens*: take an intermediate layer's state and decode it with the model's own output head, as if the model had to answer right then. This repository does the same for ESMFold's trunk, with two decoders the model already has:

- **The distogram head** turns a block's pair state into a distance map (a probability over 64 distance bins for each residue pair). You get a contact map per block.
- **The structure module** turns a block's state (both streams) into full 3D coordinates. You get a PDB file per block, and one multi-model file that plays as a movie in PyMOL or ChimeraX.

Before decoding, each block's state is **centered**: subtract the average state at that block and add the average state at the last block, with averages taken over a random set of Swiss-Prot proteins. That is all the lens does, with no fitted matrix. (A fitted Jacobian lens, adapted from Anthropic's [jacobian-lens](https://github.com/anthropics/jacobian-lens), is included for comparison; in our tests it did no better than centering alone.)

Some cautions, also in the notebook:

- ESMFold does not simulate folding. Block order is the order the model computes in, not the protein's physical time.
- The structure module and the confidence (pLDDT) head were only trained on the last block's output. Early readouts are what they build from an unfinished state, and early structures are not real molecules. For early blocks, the contact map is the more honest readout.
- By default ESMFold runs the trunk four times (recycling). The walkthrough uses one pass so that block 0 really is the start; `NUM_RECYCLES` at the top of section 5 changes this.

## Running it in Colab

1. Open `walkthrough.ipynb` in Google Colab (File > Open notebook > GitHub, and paste this repository's address).
2. Runtime > Change runtime type > GPU. A free T4 is enough.
3. Run the cells in order. The first cell clones this repository and installs Biopython; Colab already has PyTorch and transformers. ESMFold's weights (`facebook/esmfold_v1`, about 8 GB) download from Hugging Face the first time.

The walkthrough builds the lens, plots distance maps per block for T4 lysozyme against its crystal structure (2LZM), runs a scrambled-sequence control, and writes a PDB per block.

To use the code without the notebook:

```python
from transformers import EsmForProteinFolding
import esmfold_jlens as J, esmfold_structure_lens as S

model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1").cuda()
model.esm = model.esm.half()
trunk = J.ESMFoldTrunk(model)

blocks = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 46]
mean_seqs = [e["sequence"] for e in J.random_uniprot_sample(20, seed=0)]
slens = S.StructureLens.fit(trunk, mean_seqs, blocks=blocks, num_recycles=0)
rows = S.block_structures(trunk, slens, my_sequence, name="my_protein")   # PDBs in ./block_structures
```

## Files

- `walkthrough.ipynb`: the Colab walkthrough.
- `esmfold_structure_lens.py`: structure-module readout per block (`StructureLens`, `block_structures`).
- `esmfold_jlens.py`: the distogram lens (`identity_lens`, `scan_blocks`, `plot_maps`), the optional Jacobian fit (`fit`), and helpers for reading PDB files, CA RMSD, contact precision and random UniProt samples.
- `figures/`: the figure above and two animations (T4 lysozyme and ubiquitin).

## Related work

Lu et al. 2026, [arXiv:2602.06020](https://arxiv.org/abs/2602.06020), study ESMFold's trunk with linear probes for residue distances and with activation patching and steering. This repository takes a different route: instead of training probes, it decodes every block with ESMFold's own distogram head and structure module, so each block gives a contact map and a full 3D structure.

## How this was made, and how far to trust it

Most of the code here was written by Claude. I'm a biochemist, not a programmer, so read the code with that in mind: trust, but verify.

The checks the results rest on:

- Each block's distance map is scored against T4 lysozyme's crystal structure (2LZM), not only against ESMFold's own final answer.
- A scrambled version of the sequence goes through the same lens as a control, so finding contacts in a scrambled chain doesn't count as knowing the fold.
- The walkthrough runs one pass of the trunk, so block 0 isn't already carrying the recycled answer.
- Early block structures aren't real molecules (they're crushed and full of clashes), so for early blocks the contact map is the readout to trust.

If something looks wrong, please open an issue.

## License

MIT (see `LICENSE`), except `esmfold_jlens.py`, which is adapted from Anthropic's jacobian-lens and stays under the Apache License 2.0 (see `LICENSE-APACHE` and the file's header). ESMFold's weights are released by Meta under the MIT license; transformers is Apache-2.0.
