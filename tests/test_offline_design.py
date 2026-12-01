"""Discover experiment tests without modifying the frozen project configuration."""
from experiments.task_preferences.tests.test_design import (
    DesignTests, MeasurementTests, AuditTests, ExplorerTests, EvidenceTests,
)
