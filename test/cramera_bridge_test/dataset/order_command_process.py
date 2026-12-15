"""
A process of an order command, as the plan builder starts one: it answers a validation
report with itself, prints a line before it answers, and registers an exit handler, as
CRAM's imports do, that leaves a file beside the answer once the interpreter tears
itself down.
"""

from __future__ import annotations

import atexit
import sys
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import Any

from cramera_bridge.plans.order_command import OrderCommand
from cramera_protocol.validation import ValidationReport

TEARDOWN_FILE = "teardown.txt"
"""
The file the exit handler leaves beside the answer.
"""

ANSWERING = "answering the order"
"""
The line the command prints before it answers.
"""


@dataclass(frozen=True)
class EchoingCommand(OrderCommand):
    """
    Answers a validation report with itself.
    """

    def answer(self, order: Any) -> ValidationReport:
        print(ANSWERING)
        return ValidationReport.from_json(order)


if __name__ == "__main__":
    teardown = Path(sys.argv[2]).with_name(TEARDOWN_FILE)
    atexit.register(lambda: teardown.write_text("torn down", encoding="utf-8"))
    EchoingCommand().main(sys.argv[1:])
