"""Turn an exported copy of this repository into the "Reasoner Experiment" Reachy Mini app.

    python scripts/space/rename_build.py <build-dir> <full-sha> <ref>

Run by scripts/build_space.sh on a `git archive` export, never on the working tree. It renames the
package so the build installs next to the conversation app in the robot's shared venv instead of
replacing it, gives it its own settings directory, sets the experiment defaults, and writes the
Space files (README, landing page, robot test runbook). Every edit must match exactly once, so a
change upstream that moves one of these lines stops the build instead of shipping a half-renamed app.
"""

import re
import sys
import shutil
from pathlib import Path


OLD_PKG = "reachy_mini_conversation_app"
NEW_PKG = "reachy_mini_reasoner_experiment"
OLD_DATA_PKG = "reachy_talk_data"
NEW_DATA_PKG = "reachy_mini_reasoner_experiment_data"
OLD_CLASS = "ReachyMiniConversationApp"
NEW_CLASS = "ReachyMiniReasonerExperiment"
TITLE = "Reasoner Experiment"
SPACE_ID = "cpoisson/reachy_mini_reasoner_experiment"
FORK_URL = "https://github.com/cpoisson/reachy_mini_conversation_app"

TEXT_SUFFIXES = {".py", ".toml", ".md", ".txt", ".in", ".cfg", ".html", ".js", ".css", ".json", ".example", ".yml"}
SPACE_FILES = Path(__file__).resolve().parent


def replace_once(path: Path, old: str, new: str, count: int = 1) -> None:
    """Replace ``old`` by ``new`` in ``path``, failing unless it occurs exactly ``count`` times."""
    text = path.read_text(encoding="utf-8")
    found = text.count(old)
    if found != count:
        sys.exit(f"error: expected {count} occurrence(s) of {old!r} in {path}, found {found}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def rename_everywhere(build: Path) -> None:
    """Rename the package, data package and app class in every text file, then move the directories."""
    for path in build.rglob("*"):
        if not path.is_file() or (path.suffix not in TEXT_SUFFIXES and path.name != ".env.example"):
            continue
        text = path.read_text(encoding="utf-8")
        renamed = text.replace(OLD_PKG, NEW_PKG).replace(OLD_DATA_PKG, NEW_DATA_PKG).replace(OLD_CLASS, NEW_CLASS)
        if renamed != text:
            path.write_text(renamed, encoding="utf-8")
    src = build / "src"
    (src / OLD_PKG).rename(src / NEW_PKG)
    (src / OLD_DATA_PKG).rename(src / NEW_DATA_PKG)


def set_project_metadata(build: Path, sha: str) -> None:
    """Name, version, description and console script of the built project."""
    pyproject = build / "pyproject.toml"
    text, found = re.subn(
        r'^version = "([^"]+)"$',
        lambda match: f'version = "0.1.0+{sha[:7]}"  # upstream {match.group(1)}',
        pyproject.read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    if found != 1:
        sys.exit(f"error: expected one version line in {pyproject}, found {found}")
    pyproject.write_text(text, encoding="utf-8")
    replace_once(
        pyproject,
        'description = ""',
        'description = "Reasoner Experiment: the Reachy Mini conversation app with an announcement dispatcher"',
    )
    replace_once(pyproject, "reachy-mini-conversation-app = ", "reachy-mini-reasoner-experiment = ")


def set_names_and_settings_dir(build: Path) -> None:
    """Visible names, and a settings directory of its own beside the conversation app's."""
    pkg = build / "src" / NEW_PKG
    replace_once(pkg / "config.py", '/ "conversation_app"', '/ "reasoner_experiment"')
    replace_once(
        build / "tests" / "test_instance_path.py",
        '"reachy_mini" / "conversation_app"',
        '"reachy_mini" / "reasoner_experiment"',
    )
    replace_once(
        pkg / "utils.py",
        'argparse.ArgumentParser("Reachy Mini Conversation App")',
        f'argparse.ArgumentParser("{TITLE}")',
    )
    replace_once(
        pkg / "main.py", 'logger.info("Starting Reachy Mini Conversation App")', f'logger.info("Starting {TITLE}")'
    )
    replace_once(
        pkg / "static" / "index.html",
        "<title>Reachy Mini · Conversation</title>",
        f"<title>Reachy Mini · {TITLE}</title>",
    )


def set_experiment_defaults(build: Path) -> None:
    """Dispatcher on unless ANNOUNCEMENT_DISPATCHER_ENABLED says otherwise; trace in the settings directory."""
    pkg = build / "src" / NEW_PKG
    replace_once(
        pkg / "config.py",
        '_env_flag("ANNOUNCEMENT_DISPATCHER_ENABLED", default=False)',
        '_env_flag("ANNOUNCEMENT_DISPATCHER_ENABLED", default=True)',
        count=2,
    )
    replace_once(
        build / ".env.example", "# ANNOUNCEMENT_DISPATCHER_ENABLED=false", "# ANNOUNCEMENT_DISPATCHER_ENABLED=true"
    )
    anchor = "    # After the .env: what the user changed through the UI wins over it.\n    load_settings_into_runtime(instance_path)\n"
    replace_once(
        pkg / "main.py",
        anchor,
        anchor
        + "\n"
        + "    # Reasoner Experiment build: trace into the settings directory unless EVENT_TRACE_PATH is set.\n"
        + "    if instance_path is not None and not config.EVENT_TRACE_PATH:\n"
        + '        config.EVENT_TRACE_PATH = str(Path(instance_path) / "events.jsonl")\n'
        + '    logger.info("Instance directory: %s", instance_path)\n'
        + "    logger.info(\n"
        + '        "Announcement dispatcher: %s; event trace: %s",\n'
        + '        "on" if config.ANNOUNCEMENT_DISPATCHER_ENABLED else "off",\n'
        + "        config.EVENT_TRACE_PATH,\n"
        + "    )\n",
    )


def write_space_files(build: Path, sha: str, ref: str) -> None:
    """README with the Space frontmatter, a minimal landing page and the robot test runbook."""
    values = {"SHA": sha, "SHORT_SHA": sha[:7], "REF": ref, "FORK_URL": FORK_URL, "SPACE_ID": SPACE_ID}
    for name in ("README.md", "index.html", "style.css", "TESTING_ON_ROBOT.md"):
        text = (SPACE_FILES / name).read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace("{{" + key + "}}", value)
        if "{{" in text:
            sys.exit(f"error: unfilled placeholder in {name}")
        (build / name).write_text(text, encoding="utf-8")


def check_no_leftovers(build: Path) -> None:
    """Fail if the old package, data package or class name survived anywhere in the shipped code."""
    for path in [*(build / "src").rglob("*"), build / "pyproject.toml", build / "setup.py"]:
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            for old in (OLD_PKG, OLD_DATA_PKG, OLD_CLASS):
                if old in text:
                    sys.exit(f"error: {old!r} left in {path}")


def main() -> None:
    """Rename and configure the build directory given on the command line."""
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    build, sha, ref = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        sys.exit(f"error: {sha!r} is not a full commit sha")
    rename_everywhere(build)
    set_project_metadata(build, sha)
    set_names_and_settings_dir(build)
    set_experiment_defaults(build)
    write_space_files(build, sha, ref)
    check_no_leftovers(build)
    for stale in ("uv.lock",):
        (build / stale).unlink(missing_ok=True)
    shutil.rmtree(build / ".github", ignore_errors=True)
    print(f"Renamed {build} to {NEW_PKG} (source {sha[:7]}, {ref})")


if __name__ == "__main__":
    main()
