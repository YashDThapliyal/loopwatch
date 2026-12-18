"""Exit 1 if the value of env var SECRET appears in any given file or in any .eval log (fully decoded).

.eval logs are zstd-compressed zips, so they are decoded with Inspect and searched as JSON.
"""
import os
import sys

from inspect_ai.log import read_eval_log

secret = os.environ["SECRET"]
hits = []
for path in sys.argv[1:]:
    if path.endswith(".eval"):
        text = read_eval_log(path).model_dump_json()
    else:
        with open(path, "rb") as handle:
            text = handle.read().decode("utf-8", "replace")
    if secret in text:
        hits.append(path)
print(f"scanned {len(sys.argv) - 1} files, hits: {len(hits)}")
for h in hits:
    print(h)
sys.exit(1 if hits else 0)
