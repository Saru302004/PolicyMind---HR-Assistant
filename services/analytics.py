"""Deterministic analytics over the IBM HR attrition dataset."""

from pathlib import Path

import pandas as pd


class HRAnalyticsEngine:
    """Function-based analytics for HR data questions."""

    def __init__(self, csv_path: Path) -> None:
        """Load the HR dataset."""

        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"HR dataset not found: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)

    def answer(self, query: str) -> dict[str, object]:
        """Route an analytics query to deterministic calculations."""

        normalized = query.lower()
        if "attrition" in normalized and "department" in normalized:
            return self.attrition_by_department()
        if any(term in normalized for term in ["salary", "income", "pay", "compensation"]):
            return self.salary_analysis()
        if any(term in normalized for term in ["performance", "rating"]):
            return self.performance_insights()
        if "overtime" in normalized:
            return self.overtime_attrition()
        return self.dataset_summary()

    def attrition_by_department(self) -> dict[str, object]:
        """Calculate attrition count and rate by department."""

        table = (
            self.df.assign(attrited=self.df["Attrition"].eq("Yes"))
            .groupby("Department")
            .agg(employees=("Attrition", "size"), attritions=("attrited", "sum"), attrition_rate=("attrited", "mean"))
            .reset_index()
        )
        table["attrition_rate"] = (table["attrition_rate"] * 100).round(2)
        return {
            "answer": "Attrition by department:\n" + table.to_string(index=False),
            "confidence": 1.0,
        }

    def salary_analysis(self) -> dict[str, object]:
        """Summarize monthly income by department and attrition."""

        table = (
            self.df.groupby(["Department", "Attrition"])["MonthlyIncome"]
            .agg(["count", "mean", "median", "min", "max"])
            .round(2)
            .reset_index()
        )
        return {
            "answer": "Monthly income analysis by department and attrition:\n" + table.to_string(index=False),
            "confidence": 1.0,
        }

    def performance_insights(self) -> dict[str, object]:
        """Summarize performance ratings and attrition."""

        table = (
            self.df.groupby(["PerformanceRating", "Attrition"])
            .agg(employees=("EmployeeNumber", "count"), avg_income=("MonthlyIncome", "mean"), avg_years=("YearsAtCompany", "mean"))
            .round(2)
            .reset_index()
        )
        return {
            "answer": "Performance rating insights:\n" + table.to_string(index=False),
            "confidence": 1.0,
        }

    def overtime_attrition(self) -> dict[str, object]:
        """Compare attrition rates for overtime groups."""

        table = (
            self.df.assign(attrited=self.df["Attrition"].eq("Yes"))
            .groupby("OverTime")
            .agg(employees=("Attrition", "size"), attritions=("attrited", "sum"), attrition_rate=("attrited", "mean"))
            .reset_index()
        )
        table["attrition_rate"] = (table["attrition_rate"] * 100).round(2)
        return {
            "answer": "OverTime attrition comparison:\n" + table.to_string(index=False),
            "confidence": 1.0,
        }

    def dataset_summary(self) -> dict[str, object]:
        """Return a compact dataset summary."""

        employees = len(self.df)
        attrition_rate = round(self.df["Attrition"].eq("Yes").mean() * 100, 2)
        departments = ", ".join(sorted(self.df["Department"].dropna().unique()))
        return {
            "answer": f"The dataset has {employees} employees, an overall attrition rate of {attrition_rate}%, and departments: {departments}.",
            "confidence": 0.85,
        }
