# Neural-Guided String Fingerprints

A neural refinement method for [Instance-Optimized String Fingerprints](https://arxiv.org/abs/2507.10391), designed to improve generalization to unseen substring queries without increasing fingerprint size or introducing false negatives.

The original method uses mixed-integer programming (MIP) to assign characters to bins. Our approach learns from character context and database statistics to construct or refine these assignments while retaining conventional 4-, 8- or 16-bit fingerprints.

## Architecture

<img width="789" height="497" alt="image" src="https://github.com/user-attachments/assets/e2fa8a5f-17c2-41aa-b526-30a805bfaa86" />

## Approach

1. **Character embeddings and context:** Embed characters into 16-dimensional vectors and apply a 1D convolution with 32 filters and kernel width 3. Average the convolution outputs for each distinct character.
2. **Feature concatenation:** Combine the learned context with database and query character frequencies and the optional initial partition.
3. **Bin assignment:** Two dense layers predict bin scores. A residual connection adds the initial assignment to the scores, and softmax converts them into assignment probabilities.
4. **Differentiable objective:** Train with Adam to maximize rejection of seen nonmatching query–word pairs and minimize statistically weighted character collisions.
5. **Discrete selection:** Periodically extract fixed bin assignments using argmax and evaluate their exact seen-query FPR and collision penalty. Retain the best candidate, including the initial partition.

Only the final character-to-bin assignments are used for fingerprint construction and filtering. No neural inference is required during query execution. Using consistent assignments for database strings and queries preserves the zero-false-negative guarantee.
