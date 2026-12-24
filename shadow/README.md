# shadow

This branch is upstream's `master` plus the changes in [branches.txt](branches.txt): our own that are not merged upstream yet, and open upstream pull requests that we want.
It is made anew from those each time, so never commit to it: change a branch, or the list, and run

```sh
shadow/update.sh        # rebuild the branch here
shadow/update.sh push   # and push it, with master
```

A change that upstream merged drops out of the list. A branch that no longer merges stops the script, and the pushed branch stays as it was.

Each push also gets a tag, `shadow-<date>-<time>` (UTC), since the branch is pushed anew each time: a build that must stay the same, such as Hermes' in blole/thicket, takes its commit.
