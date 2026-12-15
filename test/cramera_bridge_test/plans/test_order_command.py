"""
The process of an order command ends as soon as its answer is written: its world and
CRAM's objects are not torn down first, which a person waiting for the answer would
otherwise wait for too.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cramera_protocol.validation import (
    StepValidation,
    StepVerdict,
    ValidationReport,
)
from test.dataset.order_command_process import ANSWERING, TEARDOWN_FILE

PROCESS = Path(__file__).parents[1] / "dataset" / "order_command_process.py"
"""
The process of an order command that answers a validation report with itself.
"""

REPORT = ValidationReport(
    steps=[StepValidation(step="step_1", verdict=StepVerdict.VALID)]
)
"""
The order the process is given.
"""


def answered(directory: Path) -> subprocess.CompletedProcess:
    """
    :param directory: Where the order, the answer and the output are kept.
    :return: The process that answered :data:`REPORT`, its standard input closed at
        once and its output written into ``output.txt``, as the plan builder starts it.
    """
    order = directory / "order.json"
    order.write_text(json.dumps(REPORT.to_json()), encoding="utf-8")
    with (directory / "output.txt").open("w", encoding="utf-8") as output:
        return subprocess.run(
            [sys.executable, str(PROCESS), str(order), str(directory / "answer.json")],
            input=b"",
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=60,
        )


def test_an_order_commands_process_ends_without_tearing_down_once_it_answered(
    tmp_path,
):
    ended = answered(tmp_path)

    assert ended.returncode == 0
    answer = json.loads((tmp_path / "answer.json").read_text(encoding="utf-8"))
    assert ValidationReport.from_json(answer) == REPORT
    assert not (tmp_path / TEARDOWN_FILE).exists()


def test_what_an_order_commands_process_printed_before_it_ended_is_kept(tmp_path):
    answered(tmp_path)

    output = (tmp_path / "output.txt").read_text(encoding="utf-8")
    assert output.splitlines() == [ANSWERING]
