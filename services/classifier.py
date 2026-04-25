"""Rule-based query classification for routing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Classification:
    """Classification result."""

    label: str
    confidence: float
    reason: str


class QueryClassifier:
    """Classify queries into policy RAG, HR analytics, or rejection."""

    analytics_terms = {
        "attrition",
        "salary",
        "income",
        "pay",
        "compensation",
        "performance",
        "rating",
        "department",
        "overtime",
        "dataset",
        "employees",
        "analysis",
        "trend",
        "average",
        "median",
        "count",
        "headcount",
        "turnover",
    }
    policy_terms = {
        "policy",
        "leave",
        "pto",
        "vacation",
        "benefits",
        "bonus",
        "conduct",
        "ethics",
        "termination",
        "resignation",
        "retirement",
        "attendance",
        "harassment",
        "cyber",
        "fraud",
        "work from home",
        "working hours",
        "training",
        "absence",
        "annual leave",
        "sick leave",
        "holiday",
        "remote",
        "hybrid",
        "wfh",
        "office",
        "workplace",
        "employee",
        "employees",
        "staff",
        "manager",
        "hr",
        "human resources",
        "company",
        "notice period",
        "probation",
        "promotion",
        "disciplinary",
        "grievance",
        "complaint",
        "misconduct",
        "confidentiality",
        "security",
        "perk",
        "perks",
        "reimburse",
        "reimbursed",
        "reimbursement",
        "expense",
        "expenses",
        "payroll",
        "appraisal",
        "development",
        "onboarding",
        "new hire",
        "code of conduct",
        "anti fraud",
        "anti corruption",
    }
    out_of_domain_terms = {"weather", "movie", "recipe", "sports", "stock", "crypto"}

    def classify(self, query: str) -> Classification:
        """Classify an incoming query."""

        normalized = query.lower()

        analytics_score = sum(1 for term in self.analytics_terms if term in normalized)
        policy_score = sum(1 for term in self.policy_terms if term in normalized)

        if any(term in normalized for term in self.out_of_domain_terms) and policy_score == 0 and analytics_score == 0:
            return Classification(label="reject", confidence=0.9, reason="Out-of-domain term matched")
        if analytics_score > policy_score and analytics_score > 0:
            return Classification(label="analytics", confidence=min(0.95, 0.55 + analytics_score * 0.1), reason="Analytics terms matched")
        if policy_score > 0:
            return Classification(label="rag", confidence=min(0.95, 0.55 + policy_score * 0.1), reason="Policy terms matched")
        return Classification(label="reject", confidence=0.65, reason="No HR policy or dataset intent detected")
