from collections import defaultdict
from typing import Any

from rich.console import Console
from rich.table import Table


class DetectionSummary:
    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)
        self.confidence_totals: dict[str, float] = defaultdict(float)

    def add(self, detections: list[dict[str, Any]]) -> None:
        for detection in detections:
            class_name = str(detection["class_name"])
            self.counts[class_name] += 1
            self.confidence_totals[class_name] += float(detection["confidence"])

    def print(self, title: str = "Detection Summary") -> None:
        table = Table(title=title)
        table.add_column("Class", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Avg Confidence", justify="right")

        for class_name in sorted(self.counts):
            average = self.confidence_totals[class_name] / self.counts[class_name]
            table.add_row(class_name, str(self.counts[class_name]), f"{average:.1%}")

        if not self.counts:
            table.add_row("No detections", "0", "N/A")

        Console().print(table)


def print_detection_summary(
    detections: list[dict[str, Any]],
    title: str = "Detection Summary",
) -> None:
    summary = DetectionSummary()
    summary.add(detections)
    summary.print(title)
