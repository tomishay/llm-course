"""Run one day's tests and log how it went.

    python progress.py 4            # test your day-4 exercises, then log the session
    python progress.py 4 --no-log   # just run the tests
    python progress.py summary      # print your log so far

The log (progress.json) is what Phase 2 adapts to, so please fill in the prompts honestly.
"""
import datetime
import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent
LOG = ROOT / "progress.json"


class Tally:
    def __init__(self):
        self.passed, self.failed = [], []

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.failed:
            (self.passed if report.passed else self.failed).append(report.nodeid.split("::")[-1])


def ask(prompt, cast=str, default=None):
    raw = input(prompt).strip()
    try:
        return cast(raw) if raw else default
    except ValueError:
        return default


def main(argv):
    if not argv or argv[0] == "summary":
        for e in json.loads(LOG.read_text()) if LOG.exists() else []:
            print(f"day {e['day']:>2}  {e['passed']}/{e['total']} tests  "
                  f"{e['minutes']} min  confidence {e['confidence']}/5  {e['notes'] or ''}")
        return
    day = int(argv[0])
    folders = sorted(ROOT.glob(f"day{day:02d}_*"))
    if not folders:
        sys.exit(f"no folder for day {day}")
    tally = Tally()
    pytest.main(["-q", "--no-header", "-p", "no:cacheprovider", str(folders[0])], plugins=[tally])
    total = len(tally.passed) + len(tally.failed)
    print(f"\nDay {day}: {len(tally.passed)}/{total} tests passed"
          + (" (checking SOLUTIONS, not your code)" if os.getenv("SOLUTIONS") else ""))
    if "--no-log" in argv or os.getenv("SOLUTIONS"):
        return
    entry = {
        "day": day,
        "date": datetime.date.today().isoformat(),
        "passed": len(tally.passed),
        "total": total,
        "failed_tests": tally.failed,
        "minutes": ask("Minutes spent (number): ", int),
        "confidence": ask("Confidence with today's topic, 1-5: ", int),
        "peeked_at_solutions": ask("Peeked at solutions? (y/n): ", lambda s: s.lower().startswith("y")),
        "notes": ask("What was hard or confusing? (one line, optional): "),
    }
    log = json.loads(LOG.read_text()) if LOG.exists() else []
    log = [e for e in log if e["day"] != day] + [entry]
    LOG.write_text(json.dumps(sorted(log, key=lambda e: e["day"]), indent=2))
    print(f"Logged to {LOG.name}.")


if __name__ == "__main__":
    main(sys.argv[1:])
