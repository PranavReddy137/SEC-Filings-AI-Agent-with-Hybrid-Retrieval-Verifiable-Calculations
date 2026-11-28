# cpai development

- Use `main` as the local baseline. Read the workspace's authoritative context and milestone notes before changing code. Keep private instructions, working notes, approvals, and runtime state out of tracked files.
- Commit one verified behavior change or milestone at a time. Use a short imperative subject, such as `Validate fiscal period boundaries`. Use the body for the reason, meaningful verification results, and known limitations.
- Stage reviewed paths explicitly. Before committing, inspect `git diff --cached` and run `git diff --cached --check`. Review new files for secrets, personal paths and metadata, unreviewed third-party content, and large or generated artifacts.
- Run the applicable offline tests and checks. Run `make check-context` in the local workspace to check both authoritative files. Record any checks skipped and why.
- Use only the approved repository-local identity and actual commit dates. Use annotated `vX.Y.Z` tags for accepted checkpoints and document measured results in the changelog.
