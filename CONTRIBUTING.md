# Contributing

[pr]: https://github.com/ibm/cofrnets/compare
[released]: https://help.github.com/articles/github-terms-of-service/

We are pleased that you would like to contribute to CoFrNets. We welcome both reporting issues and submitting pull requests.

## Questions, comments and ideas
[GitHub Discussions](https://github.com/IBM/CoFrNets/discussions) is the place for any questions, comments and ideas for potential contributions that you would like to discuss with the community. Use it before opening an issue or a pull request if you are not sure that your idea fits, and use [issues](https://github.com/ibm/cofrnets/issues) for bugs.

## Code of conduct
This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). By taking part you agree to uphold it. To report a concern, contact the maintainers in [MAINTAINERS.md](MAINTAINERS.md). Report security vulnerabilities as described in [SECURITY.md](SECURITY.md), not in public issues.

## Reporting issues
Please make sure to include any potentially useful information in the issue, so we can pinpoint the problem faster without going back and forth.

- What SHA of CoFrNets are you running? If this is not the latest SHA on the main branch, please check whether the problem persists with the latest version.
- Python and PyTorch versions.
- The `CoFrNet` options you used (the output of `net.config()` is ideal) and a minimal script that reproduces the problem.

## Contributing a change
Contributions to this project are [released][released] to the public under the project's [open source license](LICENSE). The code under `examples/nanogpt/` is adapted from nanoGPT and remains under its own [MIT license](examples/nanogpt/LICENSE).

### Developer Certificate of Origin (DCO)

All commits must be signed off. By adding a `Signed-off-by` line, you certify that you agree to the
[Developer Certificate of Origin](https://developercertificate.org) (version 1.1), reproduced here:

> By making a contribution to this project, I certify that:
>
> (a) The contribution was created in whole or in part by me and I have the right to submit it under the open source license indicated in the file; or
>
> (b) The contribution is based upon previous work that, to the best of my knowledge, is covered under an appropriate open source license and I have the right under that license to submit that work with modifications, whether created in whole or in part by me, under the same open source license (unless I am permitted to submit under a different license), as indicated in the file; or
>
> (c) The contribution was provided directly to me by some other person who certified (a), (b) or (c) and I have not modified it.
>
> (d) I understand and agree that this project and the contribution are public and that a record of the contribution (including all personal information I submit with it, including my sign-off) is maintained indefinitely and may be redistributed consistent with this project or the open source license(s) involved.

The sign-off is a line at the end of each commit message, with a name and an email address that match the commit author:

```
feat: this is my commit message

Signed-off-by: Random J Developer <random@developer.example.org>
```

`git commit -s` adds the line for you. To avoid forgetting it, run `git config --global format.signoff true`, or add a `-s` alias.

A DCO bot checks every commit in a pull request, including those from members of the organization, and a pull request with an unsigned commit cannot be merged. If you forgot:
- for the last commit, run `git commit --amend -s --no-edit` and `git push --force-with-lease`;
- for several commits, run `git rebase --signoff main` and `git push --force-with-lease`.

### AI-assisted contributions
AI tools are welcome, and the person who submits a change is responsible for it, exactly as if they had written every line.

- **You sign off, not the tool.** The `Signed-off-by` line is your certification under the DCO, so add it yourself (`git commit -s`) after you have read and understood the change. Do not have an AI agent sign off for you without reviewing its work.
- **Review everything.** You must be able to explain and defend the change, and you must have run the tests.
- **Disclose assistance.** Keep, or add, a trailer that names the tool, such as `Assisted-by: <tool>` or `Co-Authored-By: <tool>`. It is a record for reviewers and does not replace your sign-off.
- **Check provenance.** Do not submit generated code that you suspect is copied from a project with an incompatible license.

### Development setup
We use [uv](https://docs.astral.sh/uv/) as the package manager. Python 3.12 is recommended; 3.10 and 3.11 are also supported. From the repository root:

```sh
uv venv --python 3.12
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
uv pip install -e "./core[test]" pre-commit
pre-commit install
```

### License headers
Every new Python file (except under `examples/nanogpt/`, which stays MIT) starts with a copyright line and the license identifier:

```
# Copyright <year> <holder>
# SPDX-License-Identifier: Apache-2.0
```

The identifier is required; the `license-headers` pre-commit hook and CI check it
(`python scripts/check_license_headers.py`). The copyright line is not checked: you keep the
copyright in your contribution and may name yourself or your employer as the holder (existing files
say `Copyright IBM Corp. 2026`). By signing off your commits (DCO) you license your contribution
under Apache 2.0.

### Tests
Changes to `core/` should come with tests in `core/tests/`. Run them from the repository root:

```sh
pytest core/tests
```

The tests (on Python 3.10, 3.11 and 3.12), the univariate notebook run, the license-header check and the secrets scan below run in CI on every pull request and must pass before a change is merged.

## Secret scanning
This repository uses IBM's [detect-secrets](https://github.com/ibm/detect-secrets) to scan for secrets before code is pushed. The `pre-commit install` step above sets up the hook, which runs on every commit against the `.secrets.baseline` file.

To run the scan on demand:
```sh
pre-commit run detect-secrets --all-files
```

To update the secrets baseline manually, run:
```sh
detect-secrets scan --update .secrets.baseline
```

To audit detected secrets, use:
```sh
detect-secrets audit .secrets.baseline
```

If the pre-commit hook raises an error but the audit command succeeds with just `Nothing to audit!`, run `detect-secrets scan --update .secrets.baseline` to perform a full scan and then repeat the audit command.

## Submitting a pull request

1. Clone the repository (or fork it, if you do not have write access).
2. Create a new branch: `git checkout -b my-branch-name`
3. Make your change with tests, sign off your commits (`git commit -s`), and make sure `pytest core/tests` and the pre-commit hook pass.
4. Push your branch and [submit a pull request][pr].
5. Wait for your pull request to be reviewed and merged.
