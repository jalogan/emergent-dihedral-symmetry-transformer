


# Emergent Dihedral Symmetry in a 1-Layer Transformer

This project investigates whether a minimal 1-layer Transformer can **learn and internally represent the symmetry algebra of the dihedral group D₃**, the symmetry group of an equilateral triangle.  
Rather than hard-coding group invariances or training on compositions, the model is trained **bottom-up** on single operators (`E`, `R`, `R²`, `S`, `SR`, `SR²`) to see if the internal representations and learned circuits exhibit **closure under composition**.

The analysis combines:
- **Mechanistic interpretability:** probing circuits with activation patching and composition tests.  
- **Representation theory:** checking closure of the learned group action.  
- **Sparse autoencoders (SAE):** disentangling features and studying superposition in hidden space.

---

## Overview of the Pipeline

1. **Train a minimal transformer** (`train.py`) on the six symmetry operations of D₃.
2. **Compose operator circuits** (`compose_circuits_hook_*.py`) to test whether closure holds across subcircuits (encoder, LN1+attention, attention-only).
3. **Cache post-encoder activations** (`cache_post_encoder.py`) for all operators and vertices.
4. **Train sparse autoencoders** (`LinearSAE.py`) to learn feature directions in hidden space.
5. **Analyze operator representations** (`analysis.py`):
   - Generate heatmaps in SAE and hidden space.
   - Compute overlap matrices and PCA projections.
   - Quantify superposition and aliasing.
6. **Visualize closure results** (`plot_clr_heatmaps.py`).


All package requirements are in requirements.txt
(Install with pip install -r requirements.txt)

You can run the entire workflow with:
```bash
bash run_analysis



