# History

## 0.1.0 (unreleased)

A rewrite. In 0.0.2 jammed code usually did not run: `__init__`, keyword arguments and strings containing `#` were
all mangled.

* Every transform in a level is now designed to preserve behaviour, and is tested by running original and jammed code.
* New transforms: inverted conditions, encoded numbers, encoded strings, indirect attributes, decoy comments and Unicode
  identifiers (now using letters Python treats as identical). Opt-in: `strip-docstrings`, `rename-module-names`.
* `llmjammer verify` and `jam --test` run your own tests against the original and the jammed code.
* `unjam` restores the original file byte for byte, comments included, from a local `.llmjammer/` vault.
* `llmjammer git install` sets up a git clean/smudge filter in place of five hooks.

Breaking changes:

* `Obfuscator` is replaced by `Project` and `jam_source`.
* `.jammapping.json` is no longer used. Restore files jammed by 0.0.x from git history.
* Removed `install-hooks`, `hooks-status`, `git-ready`, `status` and `setup-github-action`. Jamming in CI would throw
  the vault away, so there is no replacement for the last one. Delete any hooks and workflow that 0.0.x created.
* `.jamconfig`: `obfuscation_level` is now `level` (the old name still works). `preserve_docstrings`,
  `use_encryption` and `encryption_key` are ignored; docstrings are kept unless you enable `strip-docstrings`.

## 0.0.2 (2025-01-27)

* Fixed critical bug where llmjammer could corrupt its own installation
* Improved comment obfuscation to prevent syntax errors from problematic characters
* Added self-protection mechanism to exclude llmjammer package from obfuscation
* Enhanced validation in comment encoding/decoding to handle quotes, braces, and backslashes
* Replaced f-strings with safer string concatenation in comment obfuscation
* Added comprehensive tests for self-protection and comment obfuscation safety
* Improved error handling and validation throughout the obfuscation process

## 0.0.1 (2025-07-26)

* First release on PyPI.
