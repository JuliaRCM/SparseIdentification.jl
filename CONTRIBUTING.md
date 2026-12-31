# Contributing

## Development setup

`SparseIdentification.jl` requires Julia 1.13 or later.

Clone the repository and instantiate the package environment:

```sh
git clone https://github.com/JuliaRCM/SparseIdentification.jl.git
cd SparseIdentification.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Running tests

Run the default test suite (`core` and `slow` groups) with `--check-bounds=auto`, matching CI:

```sh
julia --project=. --check-bounds=auto -e 'using Pkg; Pkg.test(; julia_args = ["--check-bounds=auto"])'
```

To run a single test group (`"core"`, `"slow"`, or `"doctests"`), pass `test_args`:

```sh
julia --project=. --check-bounds=auto -e 'using Pkg; Pkg.test(; test_args = ["core"], julia_args = ["--check-bounds=auto"])'
```

### Building the documentation

`docs/Project.toml` references the local checkout through `[sources]`. Instantiate the
documentation environment and build the manual:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

### Formatting and changelog entries

- Format modified Julia files with `JuliaFormatter`, which reads this repository's
  `.JuliaFormatter.toml`.
- Pull requests that change `src/`, `ext/`, or `Project.toml` outside `[compat]` require a
  fragment under `changelog.d/` (see [changelog.d/README.md](changelog.d/README.md)) or a
  `Changelog: none` commit trailer.

## Git hooks

`.githooks` holds two hooks, `pre-commit` and `pre-push`. Each is a shell launcher that runs its
Julia program, `pre-commit.jl` or `pre-push.jl`; `test-layout.jl` and `check.jl` hold the
test-layout and staged-diff checks of `pre-commit`.

The hooks are **not active in a fresh clone**, because `core.hooksPath` is local configuration and
does not travel with a push. Enable them once per clone:

```sh
git config core.hooksPath .githooks
```

**`pre-commit`** runs when a commit stages a `.jl` file (including a `.jl` deletion) or changes
anything under `test/`. Any other commit passes without starting Julia. It refuses a staged `.jl`
file that also has unstaged changes, because the stages read files on disk. It runs these stages:

- **Test layout** (stage 0), on a commit that touches `test/` (any file type): **blocks** when the
  tests do not follow the shared test-layout convention (`.githooks/test-layout.jl`).
- **Tense lint** (stage 0.5), via `.githooks/check.jl` on the staged diff: **advisory** — warns
  when added lines in comments, docstrings, `README.md`, `KNOWN_ISSUES.md`, `docs/src/`,
  `CLAUDE.md`, or `AGENTS.md` date their text or narrate history. The `Static checks` CI job runs
  `.githooks/check.jl range` on pull requests and blocks on `changelog`, `tense`, and `format`.
- **JuliaFormatter** (stage 1), on staged `.jl` files, with this repository's `.JuliaFormatter.toml`:
  **blocks** a file that is not formatted or fails to parse. Requires JuliaFormatter 2.14 or newer,
  loaded from `RESEARCH_HARNESS_JULIA` (default `~/.local/share/research-harness/julia`) or Julia's
  load path.
- **`fatou lint`** (stage 2), on staged `.jl` files, when `fatou` is on `PATH` (60 s limit):
  **advisory**, because some findings are false positives.
- **Unicode NFC** (stage 2.5), on staged `.jl` files: **blocks** a file that is not NFC-normalised
  (`s == Unicode.normalize(s, :NFC)`). Characters without a precomposed code point (`q̇`, `v̄`, `f̄`)
  remain two code points in NFC. The script `githooks/nfc.jl` from the shared hook set normalises a
  file (`julia --startup-file=no nfc.jl --apply <files>`).
- **ast-grep** (stage 2.7), on staged `.jl` files, when `ast-grep` is on `PATH` and a trusted
  configuration is available (60 s limit): **blocks** on `error`-severity hits on lines added by
  the commit, and is **advisory** on existing lines and on `warning` or `hint` hits. A non-empty
  `RESEARCH_HARNESS_AST_GREP_CONFIG` takes precedence and must be an absolute path to a
  configuration file resolving outside the checkout; an invalid override skips the stage without
  falling back to a parent configuration. Otherwise, the hook uses the nearest `sgconfig.yml` in a
  directory strictly above the checkout (ignoring any `sgconfig.yml` inside the checkout) whose
  resolved path lies outside the checkout. Skipped when `ast-grep` or a valid trusted configuration
  is absent.
- **Package load** (stage 3), when a `.jl` file is staged or deleted (600 s limit): **blocks** when
  `using SparseIdentification` fails in a fresh Julia process (such as on a syntax error or broken
  `include`).

**`pre-push`** runs the full test suite (`Pkg.test` with `--check-bounds=auto`) **only when the
push updates `main` or `master`**. A push to another branch skips the suite and leaves testing to
CI. The suite can run for 10–30 minutes in large packages and prints little while running; that is
not a network hang. It runs in its own process group: interrupting the hook forwards `SIGINT` to
the group (followed by `SIGKILL` after 30 s) and reports the group ID only if processes remain.

Either hook can be bypassed for a single command with `--no-verify`, for a change you know it does
not apply to:

```sh
git commit --no-verify
git push --no-verify
```

The hooks are generated from the shared hook set in
[michakraus/ResearchHarness](https://github.com/michakraus/ResearchHarness) (`githooks/` and
`scripts/test-layout.jl`) and are byte-identical across the related repositories. Edit them there
rather than here: the next install overwrites local edits.
