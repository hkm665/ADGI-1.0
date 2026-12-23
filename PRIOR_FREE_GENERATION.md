# Prior-free structural candidate generation

`revise_model_structure` now accepts an explicitly empty `dataset.models` list. In that mode it enumerates bounded subsets of declared variables and solves exact rational affine systems from TRAIN observations only. It retains only uniquely identified affine parameterizations, records inconsistent/underdetermined subset counts, and records candidate-cap truncation. No seed model is read or synthesized from validation observations. The existing seed-edited path remains unchanged when seed models are supplied.

This is a finite prior-free baseline for affine structures, not unrestricted structure discovery. It does not infer arbitrary nonlinear operators or prove that the true structure lies in the enumerated grammar. Piecewise candidates, when enabled, are composed from TRAIN-derived affine candidates and TRAIN split thresholds.
