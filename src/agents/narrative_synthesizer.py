"""Executive narrative synthesis with a deterministic default."""

from agents.llm_adapter import generate_narrative_result
from agents.state import Finding, RCAState

_MAX_SIGNIFICANT_FINDINGS = 15
_MAX_FALLBACK_FINDINGS = 10
_MAX_SUBGROUPS = 10


def _select_findings_for_narrative(findings: list[Finding]) -> list[Finding]:
    """Prefer statistically significant drivers and bound prompt size."""

    significant = [
        finding
        for finding in findings
        if finding.is_statistically_significant and finding.confidence_tier != "noise"
    ]
    if significant:
        return significant[:_MAX_SIGNIFICANT_FINDINGS]
    return findings[:_MAX_FALLBACK_FINDINGS]


def synthesize_narrative(state: RCAState) -> RCAState:
    """Create an executive diagnostic from validated computed findings."""

    selected_findings = _select_findings_for_narrative(state.findings)
    result = generate_narrative_result(
        metric_name=state.metric_name,
        findings=[finding.model_dump() for finding in selected_findings],
        subgroups=state.subgroups[:_MAX_SUBGROUPS],
    )
    state.narrative = result.narrative
    state.narrative_source = result.source
    state.provider_error = result.provider_error
    state.trace.append("narrative_synthesizer")
    return state
