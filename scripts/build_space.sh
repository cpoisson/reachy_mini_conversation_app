#!/usr/bin/env bash
# Build the "Reasoner Experiment" Reachy Mini app from a git ref, check it, and optionally upload it to
# its Hugging Face Space.
#
#   scripts/build_space.sh [--upload] [--skip-tests] <ref> [build-dir]
#
# Robot apps share one venv, so a build shipped as reachy_mini_conversation_app would replace the
# conversation app installed there. The source keeps its name; this script exports <ref> with
# `git archive`, renames the package in the export only (scripts/space/rename_build.py), sets the
# experiment defaults and adds the Space files. Then it checks the build: an install in a fresh venv
# with an import smoke test, `reachy-mini-app-assistant check`, and the test suite (unless --skip-tests).
#
# With --upload, it sends the build to the private Space cpoisson/reachy_mini_reasoner_experiment, except
# the patterns of scripts/space/publish_exclude.txt, and deletes from the Space every file not in this
# upload. The commit message names the source commit. Needs `uv`, and `hf auth login` for --upload.
set -euo pipefail

space_id="cpoisson/reachy_mini_reasoner_experiment"
upload=0
run_tests=1
positional=()
for arg in "$@"; do
  case "$arg" in
    --upload) upload=1 ;;
    --skip-tests) run_tests=0 ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "error: unknown option $arg" >&2; exit 2 ;;
    *) positional+=("$arg") ;;
  esac
done
if [[ ${#positional[@]} -lt 1 || ${#positional[@]} -gt 2 ]]; then
  echo "usage: scripts/build_space.sh [--upload] [--skip-tests] <ref> [build-dir]" >&2
  exit 2
fi
ref="${positional[0]}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(git -C "$script_dir" rev-parse --show-toplevel)"
sha="$(git -C "$repo_root" rev-parse --verify "${ref}^{commit}")"
work="$(mktemp -d "${TMPDIR:-/tmp}/reasoner-experiment.XXXXXX")"
build="${positional[1]:-$work/build}"
if [[ -e "$build" && -n "$(ls -A "$build")" ]]; then
  echo "error: $build is not empty" >&2
  exit 1
fi

echo "== Export $ref ($sha) to $build"
mkdir -p "$build"
git -C "$repo_root" archive "$sha" | tar -x -C "$build"
python3 "$script_dir/space/rename_build.py" "$build" "$sha" "$ref"

echo "== Install the build in a fresh venv ($work/venv)"
# Run uv from the work dir so it does not pick up this repository's uv settings.
cd "$work"
uv venv --quiet --python 3.12 "$work/venv"
py="$work/venv/bin/python"
dev_deps=()
while IFS= read -r dep; do dev_deps+=("$dep"); done < <(
  "$py" -c 'import sys, tomllib; print("\n".join(tomllib.load(open(sys.argv[1], "rb"))["dependency-groups"]["dev"]))' \
    "$build/pyproject.toml"
)
uv pip install --quiet --python "$py" "$build" "${dev_deps[@]}"

echo "== Import smoke test"
"$py" - <<'PY'
import importlib.util
from importlib.metadata import entry_points
from importlib.resources import files
from pathlib import Path

from reachy_mini import ReachyMiniApp

eps = {ep.name: ep for ep in entry_points(group="reachy_mini_apps")}
ep = eps["reachy_mini_reasoner_experiment"]
app_class = ep.load()
assert issubclass(app_class, ReachyMiniApp), app_class
assert ep.value == "reachy_mini_reasoner_experiment.main:ReachyMiniReasonerExperiment", ep.value
assert "reachy_mini_conversation_app" not in eps, "the build must not register the conversation app"
assert importlib.util.find_spec("reachy_mini_conversation_app") is None, "conversation app package installed"
assert importlib.util.find_spec("reachy_talk_data") is None, "conversation app data package installed"

from reachy_mini_reasoner_experiment import config as config_mod

assert config_mod.config.ANNOUNCEMENT_DISPATCHER_ENABLED is True, "dispatcher must default to on"
profiles = files("reachy_mini_reasoner_experiment_data").joinpath("profiles")
assert profiles.joinpath("default", "profile.md").is_file(), "default profile missing from the wheel"
static = files("reachy_mini_reasoner_experiment").joinpath("static", "index.html")
assert static.is_file(), "web UI missing from the wheel"
src = Path(config_mod.__file__).read_text()
assert '/ "reasoner_experiment"' in src, "settings directory not renamed"
print(f"OK: {ep.name} -> {app_class.__name__}; dispatcher on by default; profiles and web UI packaged")
PY

echo "== reachy-mini-app-assistant check"
"$work/venv/bin/reachy-mini-app-assistant" check "$build"

if [[ "$run_tests" == 1 ]]; then
  # The suite tests the upstream defaults, so it runs with the dispatcher off; the smoke test above
  # covers the build's dispatcher-on default.
  echo "== Test suite on the build (ANNOUNCEMENT_DISPATCHER_ENABLED=0)"
  (cd "$build" && ANNOUNCEMENT_DISPATCHER_ENABLED=0 "$py" -m pytest -q -p no:cacheprovider tests)
fi

if [[ "$upload" == 1 ]]; then
  echo "== Upload to $space_id"
  excludes=()
  while IFS= read -r pattern; do
    [[ -z "$pattern" || "$pattern" == \#* ]] && continue
    excludes+=(--exclude "$pattern")
  done < "$script_dir/space/publish_exclude.txt"
  hf repos create "$space_id" --repo-type space --space-sdk static --private --exist-ok
  hf upload "$space_id" "$build" . \
    --repo-type space \
    --private \
    "${excludes[@]}" \
    --delete '*' \
    --commit-message "Build of $ref at ${sha:0:7}" \
    --commit-description "Source: https://github.com/cpoisson/reachy_mini_conversation_app/commit/$sha (package renamed by scripts/build_space.sh)"
fi

echo "== Done: $build"
