import hashlib
import json
import logging
import math
import os
import random
import time
from copy import deepcopy

import numpy as np
from tqdm import tqdm

from route_planner.planning_tools.learned_repair_policy import (
    extract_repair_action_features, enumerate_repair_actions,
)
from route_planner.planning_tools.expansion_width_policy import CandidateQueryBudgetExceeded
from route_planner.search.mcts_star.and_or_tree import AndOrSearchTree


def _call_expand(expand_fn, molecule, top_k):
    try:
        return expand_fn(molecule, topk=int(top_k))
    except TypeError as exc:


        if "topk" not in str(exc):
            raise
        return expand_fn(molecule)


def _unpack_result(result):
    if result is None or not result.get("scores"):
        return None
    reactants = list(result.get("reactants") or ())
    scores = list(result.get("scores") or ())
    if not reactants or len(reactants) != len(scores):
        return None
    costs = result.get("costs")
    if costs is None:
        costs = 0.0 - np.log(np.clip(np.asarray(scores, dtype=float), 1e-3, 1.0))
    else:
        costs = np.asarray(costs, dtype=float)
    templates = result.get("templates", result.get("template"))
    templates = list(templates or (None for _ in scores))
    if len(templates) < len(scores):
        templates.extend([None] * (len(scores) - len(templates)))
    reactant_lists = [sorted(set(value.split("."))) for value in reactants]
    count = len(scores)
    sources = list(result.get("sources") or ["MODEL"] * count)
    source_ranks = list(result.get("source_ranks") or range(1, count + 1))
    source_top_ks = list(result.get("source_top_ks") or [count] * count)
    database_ids = list(result.get("database_reaction_ids") or [()] * count)
    metadata = list(result.get("candidate_metadata") or [{}] * count)
    return (
        reactant_lists, costs, templates, sources, source_ranks,
        source_top_ks, scores, database_ids, metadata,
    )


def _emit_repair_event(repair_state, event_callback, event):
    repair_state["events"].append(event)
    if event_callback is not None:
        event_callback(event)


def _execute_repair_decision(
    mol_tree,
    current,
    decision,
    expand_fn,
    max_depth,
    repair_state,
    max_attempts_per_node,
    max_total_repairs,
    event_callback,
    *,
    trigger_reason,
    requested_mode,
    effective_mode,
    backtrack_distance=0,
    candidate_scores=None,
    selected_action=None,
    fallback_reason=None,
    decision_id=None,
    state_digest=None,
    started_at=None,
):
    """Validate, query, unpack, and append candidates for one repair action."""
    is_root = current.parent is None
    if (
        current.is_known
        or current.succ
        or current.depth > max_depth
        or current.repair_attempts >= max_attempts_per_node
        or current.repair_exhausted
        or repair_state["attempts"] >= max_total_repairs
    ):
        return None
    current_width = int(current.expansion_top_k or decision.current_top_k)
    if decision.next_top_k <= current_width:
        return None
    current.repair_attempts += 1
    repair_state["attempts"] += 1
    result = None
    error = None
    try:
        result = _call_expand(expand_fn, current.mol, decision.next_top_k)
    except CandidateQueryBudgetExceeded:
        repair_state["termination_reason"] = "candidate_query_budget"
        raise
    except Exception as exc:
        error = str(exc)
    unpacked = _unpack_result(result)
    before = len(current.children)
    was_solved = bool(mol_tree.succ)
    if unpacked is not None:
        (reactants, costs, templates, sources, source_ranks,
         source_top_ks, priors, database_ids, metadata) = unpacked
        if current.open:
            mol_tree.expand(
                current, reactants, costs, templates, max_depth=max_depth,
                expansion_top_k=decision.next_top_k, sources=sources,
                source_ranks=source_ranks, source_top_ks=source_top_ks,
                priors=priors, database_reaction_ids=database_ids,
                candidate_metadata=metadata,
            )
            added = len(current.children) - before
        else:
            added = mol_tree.widen(
                current, reactants, costs, templates,
                expansion_top_k=decision.next_top_k, max_depth=max_depth,
                sources=sources, source_ranks=source_ranks,
                source_top_ks=source_top_ks, priors=priors,
                database_reaction_ids=database_ids,
                candidate_metadata=metadata,
            )
    else:
        added = 0
        current.expansion_top_k = decision.next_top_k
    current.repair_exhausted = (
        current.repair_attempts >= max_attempts_per_node or decision.capped)
    first_solution = bool(not was_solved and mol_tree.succ)
    if first_solution and repair_state.get("first_success_time") is None:
        repair_state["first_success_time"] = (
            time.time() - started_at if started_at is not None else 0.0)
        repair_state["first_success_node_id"] = current.id
    event = {
        **decision.to_dict(),
        "trigger_reason": trigger_reason,
        "requested_mode": requested_mode,
        "effective_mode": effective_mode,
        "node_id": current.id,
        "molecule": current.mol,
        "depth": current.depth,
        "root_repair": is_root,
        "backtrack_distance": int(backtrack_distance),
        "candidate_scores": candidate_scores,
        "selected_action": selected_action or (
            "WIDEN:%d:%d" % (current.id, decision.next_top_k)),
        "decision_id": decision_id,
        "state_digest": state_digest,
        "fallback_reason": fallback_reason,
        "added_candidates": int(added),
        "query_increment": 1,
        "first_solution": first_solution,
        "outcome": (
            "backend_error" if error else
            "route_closed" if first_solution else
            "candidates_added" if added else "no_candidate"
        ),
        "error": error,
    }
    _emit_repair_event(repair_state, event_callback, event)
    if added:
        repair_state["successes"] += 1
        return current
    return None


def _repair_from_node(
    mol_tree, failed_node, expand_fn, max_depth, repair_policy, repair_state,
    max_attempts_per_node, max_total_repairs, repair_root, event_callback,
    trigger_reason="no_candidate", requested_mode="rule",
    fallback_reason=None, started_at=None,
):
    """Rule mode: try the deepest failed OR node, then climb ancestors."""
    if repair_policy is None or repair_state["attempts"] >= max_total_repairs:
        return None
    current = failed_node
    visited = set()
    distance = 0
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        is_root = current.parent is None
        if (
            (not is_root or repair_root)
            and not current.is_known
            and not current.succ
            and current.depth <= max_depth
        ):
            if (current.repair_attempts < max_attempts_per_node
                    and not current.repair_exhausted):
                decision = repair_policy.decide(
                    current_top_k=(
                        current.expansion_top_k or repair_policy.base_top_k),
                    parent_rank=current.incoming_candidate_rank,
                    parent_top_k=current.incoming_parent_top_k,
                    repair_attempt=current.repair_attempts,
                    root=is_root,
                )
                if decision.next_top_k > (
                        current.expansion_top_k or repair_policy.base_top_k):
                    repaired = _execute_repair_decision(
                        mol_tree, current, decision, expand_fn, max_depth,
                        repair_state, max_attempts_per_node, max_total_repairs,
                        event_callback, trigger_reason=trigger_reason,
                        requested_mode=requested_mode, effective_mode="rule",
                        backtrack_distance=distance,
                        fallback_reason=fallback_reason, started_at=started_at,
                    )
                    if repaired is not None:
                        return repaired
                    repair_state["ancestors_climbed"] += 1
                    if repair_state["attempts"] >= max_total_repairs:
                        break
            else:
                repair_state["ancestors_climbed"] += 1
        current = current.parent.parent if current.parent is not None else None
        distance += 1
    return None


def _repair_at_trigger(
    mol_tree, failed_nodes, expand_fn, max_depth, repair_policy, repair_state,
    max_attempts_per_node, max_total_repairs, repair_root, event_callback,
    *, trigger_reason, requested_mode, effective_mode, learned_policy=None,
    iteration=0, iterations=0, query_remaining_fn=None,
    policy_warning_callback=None, started_at=None, initial_fallback_reason=None,
    repair_action_selector=None,
):
    """Make exactly one learned decision, or preserve the legacy rule loop."""
    if repair_policy is None or repair_state["attempts"] >= max_total_repairs:
        return None
    repair_state["trigger_sequence"] += 1
    trigger_sequence = repair_state["trigger_sequence"]
    fallback_reason = initial_fallback_reason
    if repair_action_selector is not None or (
            effective_mode == "learned" and learned_policy is not None):
        actions, nodes = enumerate_repair_actions(
            failed_nodes, repair_policy, max_depth=max_depth,
            max_attempts_per_node=max_attempts_per_node,
            remaining_total_repairs=max_total_repairs - repair_state["attempts"],
            repair_root=repair_root,
            attempted_action_keys=repair_state["attempted_action_keys"],
        )
        context = {
            "trigger_reason": trigger_reason,
            "open_frontier_count": sum(node.open for node in mol_tree.mol_nodes),
            "iteration": iteration,
            "iterations_remaining": max(0, iterations - iteration - 1),
            "queries_remaining": (
                query_remaining_fn() if query_remaining_fn is not None else None),
            "remaining_total_repairs": (
                max_total_repairs - repair_state["attempts"]),
        }
        rows = []
        for action in actions:
            node = nodes.get(action.node_id)
            item_context = dict(context)
            item_context["remaining_node_repairs"] = (
                max_attempts_per_node - getattr(node, "repair_attempts", 0)
                if node is not None else 0)
            rows.append(extract_repair_action_features(action, node, item_context))
        try:
            if learned_policy is not None and repair_action_selector is None:
                scores = learned_policy.score_actions(rows)
            else:

                scores = [0.0 for _ in actions]
            scored = [
                {
                    "action_key": action.key,
                    "score": float(score),
                    "features": feature_row,
                }
                for action, score, feature_row in zip(actions, scores, rows)
            ]
            state_digest = hashlib.sha256(json.dumps(
                {
                    "context": context,
                    "actions": [
                        {"action_key": row["action_key"], "features": row["features"]}
                        for row in scored],
                },
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            decision_id = "%d:%s:%d" % (
                iteration, trigger_reason, trigger_sequence)
            if repair_action_selector is not None:
                selected_key = repair_action_selector({
                    "decision_id": decision_id,
                    "state_digest": state_digest,
                    "context": dict(context),
                    "candidate_scores": scored,
                })
                selected_index = next((
                    index for index, action in enumerate(actions)
                    if action.key == selected_key
                ), None)
                if selected_index is None:
                    raise ValueError(
                        "offline repair selector returned unavailable action: %s"
                        % selected_key)
            else:
                selected_index = max(
                    range(len(actions)), key=lambda index: scores[index])
            selected = actions[selected_index]
            repair_state["attempted_action_keys"].add(selected.key)
            decision_mode = (
                "replay" if repair_action_selector is not None else "learned")
            if selected.kind == "skip":
                event = {
                    "trigger_reason": trigger_reason,
                    "requested_mode": requested_mode,
                    "effective_mode": decision_mode,
                    "decision_id": decision_id,
                    "state_digest": state_digest,
                    "node_id": None,
                    "backtrack_distance": 0,
                    "candidate_scores": scored,
                    "selected_action": selected.key,
                    "fallback_reason": None,
                    "added_candidates": 0,
                    "query_increment": 0,
                    "first_solution": False,
                    "outcome": "skipped",
                    "error": None,
                }
                _emit_repair_event(repair_state, event_callback, event)
                return None
            return _execute_repair_decision(
                mol_tree, nodes[selected.node_id], selected.decision, expand_fn,
                max_depth, repair_state, max_attempts_per_node,
                max_total_repairs, event_callback,
                trigger_reason=trigger_reason, requested_mode=requested_mode,
                effective_mode=decision_mode,
                fallback_reason=None,
                decision_id=decision_id,
                state_digest=state_digest,
                backtrack_distance=selected.backtrack_distance,
                candidate_scores=scored, selected_action=selected.key,
                started_at=started_at,
            )
        except CandidateQueryBudgetExceeded:
            raise
        except Exception as exc:
            if repair_action_selector is not None:

                raise
            fallback_reason = str(exc)
            repair_state["runtime_effective_mode"] = "rule"
            warning = {
                "type": "learned_policy_inference_fallback",
                "trigger_reason": trigger_reason,
                "requested_mode": requested_mode,
                "effective_mode": "rule",
                "reason": fallback_reason,
            }
            repair_state["warnings"].append(warning)
            if policy_warning_callback is not None:
                policy_warning_callback(warning)

    for failed_node in failed_nodes:
        repaired = _repair_from_node(
            mol_tree, failed_node, expand_fn, max_depth, repair_policy,
            repair_state, max_attempts_per_node, max_total_repairs,
            repair_root, event_callback, trigger_reason=trigger_reason,
            requested_mode=requested_mode, fallback_reason=fallback_reason,
            started_at=started_at,
        )
        if repaired is not None:
            return repaired
    return None

def search_mcts_star_routes(
    target_mol,
    target_mol_id,
    starting_mols,
    expand_fn,
    iterations,
    max_depth=10,
    viz=False,
    exclude_target=True,
    viz_dir=None,
    value_fn=lambda x: 0,
    keep_search=False,
    expansion_topk=10,
    repair_policy=None,
    repair_max_attempts_per_node=1,
    repair_max_total_repairs=10,
    repair_root=True,
    repair_event_callback=None,
    repair_mode="rule",
    repair_requested_mode=None,
    learned_repair_policy=None,
    repair_query_remaining_fn=None,
    repair_policy_warning_callback=None,
    repair_fallback_reason=None,
    repair_action_selector=None,
    source_aware_selection=False,
    mcts_exploration_constant=1.4,
    mcts_epsilon=0.10,
    mcts_random_seed=100,
):
    t0 = time.time()
    exclude_flag = False
    starting_mols = deepcopy(starting_mols)
    if exclude_target and target_mol in starting_mols:
        exclude_flag = True
        print("Exclude %s from buyable set." % target_mol)
        starting_mols.discard(target_mol)
    mol_tree = AndOrSearchTree(
        target_mol=target_mol,
        known_mols=starting_mols,
        value_fn=value_fn,
        max_depth=max_depth,
    )
    repair_state = {
        "attempts": 0,
        "successes": 0,
        "ancestors_climbed": 0,
        "events": [],
        "warnings": [],
        "attempted_action_keys": set(),
        "trigger_sequence": 0,
        "first_success_time": None,
        "termination_reason": None,
        "source_selections": {"MODEL": 0, "DATABASE": 0, "BOTH": 0},
    }
    rng = random.Random(int(mcts_random_seed))
    requested_mode = str(repair_requested_mode or repair_mode)
    effective_mode = str(repair_mode)

    i = -1
    first_succ_time = np.inf
    budget_exhausted = False

    def repair_trigger(failed_nodes, trigger_reason):
        return _repair_at_trigger(
            mol_tree, list(failed_nodes), expand_fn, max_depth, repair_policy,
            repair_state, repair_max_attempts_per_node,
            repair_max_total_repairs, repair_root, repair_event_callback,
            trigger_reason=trigger_reason, requested_mode=requested_mode,
            effective_mode=repair_state.get(
                "runtime_effective_mode", effective_mode),
            learned_policy=learned_repair_policy,
            iteration=max(i, 0), iterations=iterations,
            query_remaining_fn=repair_query_remaining_fn,
            policy_warning_callback=repair_policy_warning_callback,
            started_at=t0,
            initial_fallback_reason=repair_fallback_reason,
            repair_action_selector=repair_action_selector,
        )
    if not mol_tree.succ:
        for i in tqdm(range(iterations)):
            open_nodes = [node for node in mol_tree.mol_nodes if node.open]
            values = np.asarray([node.v_target() for node in open_nodes])
            if not open_nodes or np.min(values) == np.inf:
                failed = sorted(
                    (node for node in mol_tree.mol_nodes if not node.succ and not node.is_known),
                    key=lambda node: node.depth,
                    reverse=True,
                )
                try:
                    repaired = repair_trigger(failed, "no_frontier")
                except CandidateQueryBudgetExceeded:
                    budget_exhausted = True
                    break
                if repaired is not None:
                    if mol_tree.succ and not keep_search:
                        break
                    continue
                logging.info("No open nodes!")
                break

            mol_tree.search_status = float(np.min(values))
            if source_aware_selection and rng.random() < float(mcts_epsilon):
                m_next = rng.choice(open_nodes)
            elif source_aware_selection:
                total_visits = sum(node.selection_visits for node in mol_tree.mol_nodes)

                def source_ucb_cost(node):
                    exploration = float(mcts_exploration_constant) * math.sqrt(
                        math.log(total_visits + 2.0) / (node.selection_visits + 1.0))
                    prior_bonus = float(node.incoming_prior or 0.0) / (
                        node.selection_visits + 1.0)
                    return (
                        float(node.v_target()) - exploration - prior_bonus,
                        -float(node.incoming_prior or 0.0),
                        str(node.incoming_source or "MODEL"),
                        node.id,
                    )

                m_next = min(open_nodes, key=source_ucb_cost)
            else:
                m_next = open_nodes[int(np.argmin(values))]
            m_next.selection_visits += 1
            selected_source = str(m_next.incoming_source or "MODEL")
            repair_state["source_selections"].setdefault(selected_source, 0)
            repair_state["source_selections"][selected_source] += 1
            assert m_next.open
            expansion_error = None
            try:
                result = _call_expand(expand_fn, m_next.mol, expansion_topk)
            except CandidateQueryBudgetExceeded:
                repair_state["termination_reason"] = "candidate_query_budget"
                budget_exhausted = True
                break
            except Exception as exc:
                expansion_error = str(exc)
                logging.warning("Expansion failed for %s: %s", m_next.mol, exc)
                result = None

            m_next.expansion_top_k = int(expansion_topk)
            unpacked = _unpack_result(result)

            if unpacked is None:
                trigger_reason = "backend_error" if expansion_error else (
                    "depth_limit" if m_next.depth > max_depth else "no_candidate")
                try:
                    repaired = repair_trigger([m_next], trigger_reason)
                except CandidateQueryBudgetExceeded:
                    budget_exhausted = True
                    break
                if repaired is None and m_next.open:
                    mol_tree.expand(
                        m_next, None, None, None, max_depth=max_depth,
                        expansion_top_k=expansion_topk)
                    logging.info("Expansion fails on %s!", m_next.mol)
                if mol_tree.succ and not keep_search:
                    break
                continue

            (reactants, costs, templates, sources, source_ranks,
             source_top_ks, priors, database_ids, metadata) = unpacked
            succ, _ = mol_tree.expand(
                m_next,
                reactants,
                costs,
                templates,
                max_depth=max_depth,
                expansion_top_k=expansion_topk,
                sources=sources, source_ranks=source_ranks,
                source_top_ks=source_top_ks, priors=priors,
                database_reaction_ids=database_ids,
                candidate_metadata=metadata,
            )
            if not m_next.children:
                try:
                    repair_trigger([m_next], "filtered_to_empty")
                except CandidateQueryBudgetExceeded:
                    budget_exhausted = True
                    break

            if succ:
                if not keep_search:
                    logging.info("Synthesis route found!")
                    break
                if first_succ_time == np.inf:
                    first_succ_time = time.time() - t0

            current_depth = m_next.depth
            rollout_depth = current_depth
            rollout_succ = False
            while (
                not m_next.is_terminal()
                and not rollout_succ
                and rollout_depth - current_depth < 6
            ):
                grandchild = mol_tree._select_rollout_reaction(m_next)
                if grandchild is None:
                    break
                if grandchild.go_back:
                    m_next = grandchild
                    continue
                try:
                    succ, grandchild_succ = mol_tree.rollout(
                        grandchild,
                        expand_fn=expand_fn,
                        max_depth=max_depth,
                        expansion_top_k=expansion_topk,
                    )
                except CandidateQueryBudgetExceeded:
                    repair_state["termination_reason"] = "candidate_query_budget"
                    budget_exhausted = True
                    break
                if not grandchild.children and not grandchild.succ:
                    try:
                        repair_trigger([grandchild], "rollout_no_candidate")
                    except CandidateQueryBudgetExceeded:
                        budget_exhausted = True
                        break
                rollout_depth = grandchild.depth
                m_next = grandchild
                rollout_succ = succ if not keep_search else grandchild_succ

            if budget_exhausted:
                break
            if mol_tree.root.succ_value <= mol_tree.search_status and not keep_search:
                break

        if repair_state.get("first_success_time") is not None:
            first_succ_time = repair_state["first_success_time"]
        if not keep_search:
            logging.info(
                "Final search status | success value | iter: %s | %s | %d",
                str(mol_tree.search_status),
                str(mol_tree.root.succ_value),
                i + 1,
            )
        else:
            logging.info("Final search status | iter: %s | %d", str(mol_tree.search_status), i + 1)

    best_route = None
    all_routes = None
    if mol_tree.succ:
        best_route = mol_tree.extract_best_route()
        all_routes = mol_tree.extract_solved_routes()
        assert best_route is not None

    if viz:
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir)
        if mol_tree.succ:
            suffix = "route_optimal" if best_route.optimal else "route"
            best_route.viz_route("%s/mol_%d_%s" % (viz_dir, target_mol_id, suffix))
        mol_tree.viz_search_tree("%s/mol_%d_search_tree" % (viz_dir, target_mol_id))

    if exclude_flag:
        starting_mols.add(target_mol)
    mol_tree.repair_stats = repair_state
    return mol_tree.succ, (best_route, i + 1, all_routes, first_succ_time)
