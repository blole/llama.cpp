# shadow

This branch is upstream's `master` plus every open pull request of this repository that comes from one of its own branches, merged in the order of their numbers, and without upstream's workflows.
[contents.txt](contents.txt) says which, and at what commits.
It is made anew by [.github/shadow/shadow.py](https://github.com/blole/llama.cpp/blob/master/.github/shadow/shadow.py) whenever a pull request changes, and once a day for upstream's commits, so never commit to it.

- To put a change on it, open a pull request (a draft will do) with base `master`.
- To take one off, close its pull request.
- For an upstream pull request, push its commit to a branch here and open a pull request for that.
- One that builds on another contains it, and has to be made again when that one is rewritten.

A pull request that no longer merges leaves this branch as it was, and gets a comment that says so.
Each new version also gets a tag, `shadow-<date>-<time>` (UTC), so that a commit something was built from stays.
