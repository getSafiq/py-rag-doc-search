# Contributing to py-rag-doc-search

Thank you for considering contributing to **py-rag-doc-search**! Whether you are fixing a typo, improving documentation, adding tests, or building a new feature, your contributions are warmly welcome.

## Getting Started

1. **Fork and clone** the repository:
   ```bash
   git clone https://github.com/<your-username>/py-rag-doc-search.git
   cd py-rag-doc-search
   ```
2. **Create a virtual environment and install dev dependencies** (Python 3.11+):
   ```bash
   python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[dev]'
   ```
3. **Run the test suite and linter** to make sure everything passes locally:
   ```bash
   ruff check .
   ruff format --check .
   pytest -v
   ```

## Finding Something to Work On

- Look for issues labeled [`good first issue`](https://github.com/getSafiq/py-rag-doc-search/labels/good%20first%20issue) or [`help wanted`](https://github.com/getSafiq/py-rag-doc-search/labels/help%20wanted).
- Before starting work on a large feature, open an issue to discuss the design so we can align on the approach.

## Branch & Commit Conventions

- Create a descriptive feature branch from `main`:
  ```bash
  git checkout -b feat/your-feature-name
  ```
- Follow [Conventional Commits](https://www.conventionalcommits.org/):
  - `feat:` new feature
  - `fix:` bug fix
  - `docs:` documentation changes
  - `test:` adding or updating tests
  - `refactor:` code restructuring without behavior change
  - `chore:` tooling, dependencies, CI updates

## Pull Request Process

1. Keep PRs focused on a single concern.
2. Add or update unit/integration tests covering your changes.
3. Ensure `ruff check .`, `ruff format --check .`, and `pytest` all pass.
4. Update `README.md` or docstrings if you change public APIs or configuration options.
5. Open a PR against `main` using the PR template and link any related issue.

## Code of Conduct

Please note that this project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md). By participating, you agree to uphold its standards.
