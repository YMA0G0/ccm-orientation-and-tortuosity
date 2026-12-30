# Stage 2 Hypotheses

- **H1 (Primary)**: Learned image-conditioned $SO(2)$ parallel transport (`S2`) achieves higher subject-level Dice than parameter-matched conventional learned aggregation (`S3`) on held-out CCM test subjects.
- **H2 (Mechanism — Identity)**: Replacing `S2`'s learned transport with $U_{y\to x} = I$ at inference (`S5`) degrades `S2` Dice and `clDice`, demonstrating that `S2` uses its transport operator.
- **H3 (Mechanism — Spatial Correspondence)**: Spatially shuffling `S2`'s predicted connection field $A(I, x)$ at inference (`S4`) degrades `S2` Dice and `clDice`, demonstrating that `S2` relies on image-aligned connection geometry rather than arbitrary noise.
- **H0 (Null)**: `S2` provides no statistically significant Dice or topology advantage over `S3`, or achieves segmentation utility without relying on nontrivial transport.
