# Linear Git Repository

A rebase replays your commits on the latest project history. Replayed
commits get new IDs. Before rewriting a shared branch, agree with its
other contributors on how to preserve their work.

## Rebase your feature branch onto `main`

Check `git status` for unfinished work and commit or set it aside first.
Run `git remote -v`. These commands assume `origin` is your fork and
`upstream` is [the project remote](../../CONTRIBUTING.md#3-github-flow).
Substitute your branch name for `my-feature` throughout.

```bash
git switch my-feature
git fetch upstream
git log --oneline HEAD..upstream/main
```

The log shows project commits missing from your branch. An empty log
means you already have them. Fetching updates `upstream/main` while your
local `main` can still be several commits behind.

If you already pushed this branch, record its current tip on your fork
**before rewriting commits**. Use the same Bash terminal for the push.

```bash
git fetch origin
expected=$(git rev-parse --verify refs/remotes/origin/my-feature)
git log --oneline HEAD..origin/my-feature
```

Stop if a command fails or this second log lists commits. Review any
work on your fork that your local branch lacks before continuing.

To incorporate the missing project commits, rebase directly onto the
branch you fetched.

```bash
git rebase upstream/main
```

If Git pauses, use `git status` to locate conflicts. Edit each file,
stage it with `git add <file>` and run `git rebase --continue`. Repeat
as needed. During the rebase, `git rebase --abort` returns you to the
original branch state.

### Push the reviewed branch

Check what the pull request will contain and rerun the relevant tests.

```bash
git log --oneline upstream/main..HEAD
git diff --stat upstream/main...HEAD
```

For a first push or an update that only adds commits, use a normal push.

```bash
git push -u origin my-feature
```

Only if you rewrote commits already on your fork, use the tip recorded
above. This lease permits the rewrite only while the remote branch still
points to that commit.

```bash
git push --force-with-lease="refs/heads/my-feature:${expected:?Missing original tip}" origin my-feature
```

If the lease fails, fetch `origin` and inspect `git log --oneline HEAD..origin/my-feature`.
Reconcile new work with its author before trying again. Check **Files
changed** on the PR against the local diff.

## Squash a long commit history

To fold small corrections into the commits they fix, fetch the project
and check the branch as above. For a published branch, record the fork's
tip before starting the interactive rebase.

```bash
git rebase -i upstream/main
```

Leave the first commit as `pick`. Mark subsequent corrections `fixup` to
discard their messages or `squash` to combine their messages with the
previous one. Save the list and [review the result before pushing](#push-the-reviewed-branch).

## Troubleshooting & Quick Reference

### Reset, Rebase & History Repair
| Task | Command |
|------|---------|
| Find earlier local branch tips | `git reflog` |
| Abort an in-progress rebase | `git rebase --abort` |
| Continue after fixing conflicts in a rebase | `git rebase --continue` |
| Amend the most recent commit | `git commit --amend` |
| Cherry-pick a specific commit onto HEAD | `git cherry-pick <commit>` |
| Revert (invert) a specific commit | `git revert <commit>` |

### Merge & Conflict Resolution
| Task | Command |
|------|---------|
| Abort an in-progress merge | `git merge --abort` |
| Continue (finish) a merge after resolving conflicts | `git commit` |

### Staging & Snapshot Creation
| Task | Command |
|------|---------|
| Stage one file | `git add <file>` |
| Show unstaged changes | `git diff` |
| Show staged changes | `git diff --cached` |
| Unstage a file and keep your edits | `git restore --staged <file>` |
| Commit staged changes (concise, present-tense message) | `git commit -m "message"` |

### Branch Management
| Task | Command |
|------|---------|
| Create a new branch and switch to it | `git switch -c <new-branch>` |
| Switch to an existing branch | `git switch <branch>` |
| Delete a local branch | `git branch -d <branch>` |
| Delete a remote branch | `git push origin --delete <branch>` |
| Pull with rebase (linear history) | `git pull --rebase` |
| Check the branch and its tracking information | `git status -sb` |
| Fetch all refs and prune deleted branches | `git fetch --all --prune` |

### Stash (Shelve) Work
| Task | Command |
|------|---------|
| Stash current changes | `git stash push -m "msg"` |
| List stashes | `git stash list` |
| Re-apply and drop latest stash | `git stash pop` |

### Clean-up & Inspection
| Task | Command |
|------|---------|
| Preview which untracked files and directories Git would remove | `git clean -nd` |
| Compact one-line graph of history | `git log --oneline --graph --decorate --all` |


---

References:

- [Git: References](https://git-scm.com/book/en/v2)
- Firebase [Git in 100s](https://www.youtube.com/watch?v=hwP7WQkmECE), [Longer Video](https://www.youtube.com/watch?v=HkdAHXoRtos)
- ArjanCodes [Git Branches](https://www.youtube.com/watch?v=viAZQjs5lHk)