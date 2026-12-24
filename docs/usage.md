# Usage

Run `llmjammer COMMAND --help` for every option. The
[README](https://github.com/EricSpencer00/llmjammer#readme) covers the transforms, their limits and configuration.

| Command | What it does |
| --- | --- |
| `llmjammer jam [PATHS]` | Obfuscate files in place, saving the originals in `.llmjammer/` |
| `llmjammer unjam [PATHS]` | Restore the exact originals |
| `llmjammer verify [PATHS] --test CMD` | Run your tests on the original and the jammed code, in temporary copies |
| `llmjammer transforms` | List the transforms and their levels |
| `llmjammer init` | Write a default `.jamconfig` |
| `llmjammer git install` | Jam files as they are staged, keeping the working tree readable |
| `llmjammer git uninstall` | Remove the git filter |

## A safe first run

```bash
llmjammer verify --test "pytest -q"
llmjammer jam
```

If verification fails, turn transforms off one at a time with `--disable NAME` to find the cause. Please
[report it](https://github.com/EricSpencer00/llmjammer/issues) if no opt-in transform was involved.

`verify` copies the project to a temporary directory and puts the copy (and its `src/`) first on `PYTHONPATH`, so an
editable install doesn't hide the jammed code. Virtual environments and `.git` are not copied.
