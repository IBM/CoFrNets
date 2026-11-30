# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Checks that Python source files carry the project's license identifier.

Every Python file that is under the Apache License 2.0 must start with the line

    # SPDX-License-Identifier: Apache-2.0

(after a shebang line, and optionally after copyright lines, within the first 5 lines). A
copyright line is not required: contributors keep the copyright in their own work, so each file may
name its own holder, for example `# Copyright IBM Corp. 2026` or `# Copyright 2026 Jane Doe`.

Pass the files to check; with none, every tracked file is checked. `examples/nanogpt/` is
MIT-licensed (adapted from nanoGPT) and is skipped. Exits with 1 and lists the files that are
missing the identifier.
"""

import re
import subprocess
import sys

SKIP = re.compile(r'^examples/nanogpt/')
SPDX = '# SPDX-License-Identifier: Apache-2.0'


def has_header(path):
    with open(path, encoding='utf-8') as f:
        lines = [line.rstrip('\n') for line in f.readlines()[:5]]
    return SPDX in lines


def main(paths):
    if not paths:
        paths = subprocess.run(['git', 'ls-files'], capture_output=True, text=True,
                               check=True).stdout.split()
    missing = [p for p in paths if p.endswith('.py') and not SKIP.match(p) and not has_header(p)]
    for path in missing:
        print(f'missing license identifier: {path}')
    if missing:
        print(f'\nAdd this line near the top (with a copyright line above it):\n  {SPDX}')
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
