#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v z3 >/dev/null 2>&1; then
  echo "error: z3 not found in PATH" >&2
  exit 1
fi

total_unsat=0
file_count=0

# Collect all .smt2 files deterministically.
files=()
while IFS= read -r f; do
  files+=("$f")
done < <(find "$SCRIPT_DIR" -type f -name '*.smt2' | sort)

if [[ ${#files[@]} -eq 0 ]]; then
  echo "error: no .smt2 files found under $SCRIPT_DIR" >&2
  exit 1
fi

for f in "${files[@]}"; do
  rel="${f#"$SCRIPT_DIR/"}"
  set +e
  out="$(z3 -T:15 "$f" 2>&1)"
  rc=$?
  set -e

  if [[ $rc -ne 0 ]]; then
    echo "FAIL $rel (z3 exit $rc)" >&2
    printf '%s\n' "$out" >&2
    exit 1
  fi

  unsat_count=0
  while IFS= read -r line; do
    case "$line" in
      unsat)
        unsat_count=$((unsat_count + 1))
        ;;
      "")
        ;;
      sat|unknown|timeout|*)
        echo "FAIL $rel (unexpected z3 output: $line)" >&2
        printf '%s\n' "$out" >&2
        exit 1
        ;;
    esac
  done <<< "$out"

  if [[ $unsat_count -eq 0 ]]; then
    echo "FAIL $rel (zero unsat checks)" >&2
    exit 1
  fi

  printf "PASS %-34s %3d unsat\n" "$rel" "$unsat_count"
  total_unsat=$((total_unsat + unsat_count))
  file_count=$((file_count + 1))
done

printf "TOTAL: %d files, %d unsat checks verified\n" "$file_count" "$total_unsat"
