- **Remove retired legacy basis helpers and global evaluator cache.**
  Removes `calculate_nparams`, `hamiltonian_poly`, `EVALUATOR_CACHE`, `EVALUATOR_CACHE_LOCK`, and
  `hamilGrad_func_builder` from `SparseIdentification`. Use `nterms(basis, d)` and
  `hamiltonian_functions` instead.
