# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- The `cofrnet` package (`core/`): the `CoFrNet` module with division protections (`cap`, `logexp`),
  Gershgorin reparameterizations and a custom backward.
- Examples: tabular classification (`examples/tabular`), an interactive notebook on univariate
  functions (`examples/univariate`) and CoFrGeNets on nanoGPT (`examples/nanogpt`).
- Community files: `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `MAINTAINERS.md`, `SECURITY.md` and
  this changelog, and an SPDX license identifier on every Apache-2.0 Python file.
- A Google Colab badge and setup cell for the univariate notebook.
- Continuous integration: the tests on Python 3.10, 3.11 and 3.12, the univariate notebook executed on
  3.10 and 3.12, the license-header check and a detect-secrets scan.

[unreleased]: https://github.com/ibm/cofrnets/commits/main
