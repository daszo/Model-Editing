#!/usr/bin/env bash
# The whole local verification loop. Run it before reporting any code change.
#
# This checkout has no torch, no GPU and no data/, so nothing here proves the
# pipeline works. It proves the code parses, the baseline is still pristine and
# the diff is readable. That is the entire honest local signal.
set -u
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/../..}" || exit 1
fail=0
note() { printf '  %s\n' "$1"; }

echo "1. Python syntax"
while IFS= read -r f; do
  [ -f "$f" ] || continue
  if ! err=$(python3 - "$f" <<'PYCHK' 2>&1
import sys, traceback
p = sys.argv[1]
try:
    compile(open(p, "rb").read(), p, "exec")
except SyntaxError as e:
    print("".join(traceback.format_exception_only(e)).rstrip())
    sys.exit(1)
PYCHK
  ); then
    note "FAIL $f"; note "$err"; fail=1
  fi
done < <(git ls-files '*.py'; git ls-files --others --exclude-standard '*.py')
[ $fail -eq 0 ] && note "ok, all tracked .py parse"

echo "2. Inherited code matches upstream"
# DOME.py was the frozen baseline until it was split into util/. The invariant
# that replaced "DOME.py is byte-identical to HEAD" is this: the nine extracted
# modules must still contain the upstream code verbatim. The split was supposed
# to move lines, not edit them, so anything below 100% here means the refactor
# silently changed DOME's behaviour.
#
# Known and intended exceptions, all in the old main() which became
# pipeline.run(): the editor call, the banner strings and the arguments to the
# call that never existed.
if git cat-file -e 778cb53:DOME.py 2>/dev/null; then
  pct=$(git show 778cb53:DOME.py 2>/dev/null | python3 -c '
import sys, pathlib
up = [l.rstrip() for l in sys.stdin.read().splitlines()]
up = {l for l in up if l.strip() and not l.strip().startswith(("#", chr(34)*3, "'"'"'"*3))}
cur = set()
for m in ("hparams","covariance","model","workers","editor","cli","data","persistence","pipeline"):
    p = pathlib.Path("util", m + ".py")
    if p.is_file():
        cur |= {l.rstrip() for l in p.read_text(errors="replace").splitlines()}
print(len(up & cur) * 100 // len(up) if up else 0)
' 2>/dev/null)
  if [ "${pct:-0}" -ge 95 ]; then
    note "ok, ${pct}% of upstream code lines present verbatim in util/"
  else
    note "FAIL only ${pct}% of upstream DOME.py survives in util/; the split changed code, not just its location."
    fail=1
  fi
else
  note "skipped, upstream blob 778cb53:DOME.py not reachable"
fi

echo "3. Line endings"
for f in DOME.py MOSE.py util/editor.py; do
  [ -f "$f" ] || continue
  if head -c 20000 "$f" | grep -qU $'\r'; then
    note "ok, $f still CRLF"
  else
    note "FAIL $f lost CRLF; the diff will show every line as changed."
    fail=1
  fi
done

echo "4. Type annotations"
if [ -x .claude/scripts/typecheck.py ]; then
  tfiles=$( { git ls-files '*.py'; git ls-files --others --exclude-standard '*.py'; } | grep -v '^DOME\.py$' )
  if [ -n "$tfiles" ]; then
    # shellcheck disable=SC2086
    if tout=$(.claude/scripts/typecheck.py $tfiles 2>&1); then
      note "ok, every annotatable binding is annotated"
    else
      printf '%s\n' "$tout" | grep ERROR | sed 's/^/  /'
      note "project rule: every variable carries a type hint"
      fail=1
    fi
  fi
else
  note "skipped, typecheck.py not executable"
fi

echo
if [ $fail -eq 0 ]; then
  echo "PASS (local checks only, nothing was executed)"
else
  echo "FAIL"
fi
exit $fail
