- **The package requires `RuntimeGeneratedFunctions` 0.5.21**: `[compat]` rises from `"0.5.12"` to
  `"0.5.21"`. The package calls `RuntimeGeneratedFunctions.init`, and 0.5.21 is the first version
  that declares it public. On an older version the explicit-imports check of the tests fails. An
  environment that holds an older version can no longer install this one. No source file changes.
