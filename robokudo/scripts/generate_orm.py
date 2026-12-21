"""
Generate the ORM interface of the robokudo package: the tables a
:class:`~robokudo.failure_report.report_database.FailureReportDatabase` holds.
"""

from pathlib import Path

from krrood.ormatic.ormatic import ORMatic
from robokudo.failure_report import failure_record, report_database, run_environment
from robokudo.failure_report.failure_record import UncutStackSummary
from robokudo.failure_report.report_database import FailureReportDatabase
from robokudo.failure_report.run_environment import LoadedCheckouts

ormatic = ORMatic.from_package(
    packages=[failure_record, run_environment, report_database],
    ormatic_interface_dependencies=[],
    ignored_classes={UncutStackSummary, LoadedCheckouts, FailureReportDatabase},
    type_mappings={},
)
ormatic.make_all_tables()

ormatic_interface_path = (
    Path(__file__).parents[1] / "src" / "robokudo" / "orm" / "ormatic_interface.py"
)
with open(ormatic_interface_path, "w") as f:
    ormatic.to_sqlalchemy_file(file=f)
