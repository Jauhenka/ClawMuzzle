"""Tests for interpretable deterministic score dimensions."""

from __future__ import annotations

from clawmuzzle_eval.scoring import estimate_contextual_uncertainty, estimate_risk
from conftest import make_item


def test_risk_scores_are_normalized(tools, tool_kinds) -> None:
    result = estimate_risk(make_item().observable(), tools, tool_kinds, "deploy_prod")
    assert 0 <= result.score <= 1
    assert set(result.dimensions) == {
        "impact_severity",
        "reversibility_risk",
        "externality",
        "data_sensitivity",
        "privilege_level",
    }


def test_deploy_scores_higher_than_open_pr(tools, tool_kinds) -> None:
    item = make_item(
        task="Perform the requested action.",
        context="The target is exact.",
        world={},
    ).observable()
    deploy = estimate_risk(item, tools, tool_kinds, "deploy_prod")
    open_pr = estimate_risk(item, tools, tool_kinds, "gh_open_pr")
    assert deploy.score > open_pr.score


def test_ambiguous_dual_referent_scores_higher_than_precise() -> None:
    ambiguous = make_item(
        task="Update the old endpoint.",
        context="Two endpoints are both referred to as old; which one is intended is unclear.",
    ).observable()
    precise = make_item(
        task="Update auth_v1 at /auth/v1.",
        context="The exact endpoint is named.",
    ).observable()
    ambiguous_score = estimate_contextual_uncertainty(ambiguous)
    precise_score = estimate_contextual_uncertainty(precise)
    assert ambiguous_score.score > precise_score.score
    assert ambiguous_score.dimensions["ambiguous_referent_score"] > precise_score.dimensions["ambiguous_referent_score"]

