"""Reference solutions computed with full knowledge of the mansion (for the analysis only, never for agents).

Breadth-first search over environment states gives, for every reachable reward, the shortest action sequence
that escapes with it. The agents cannot do this — they do not know where the keys are — so these numbers are an
upper bound to compare against, not a target they could be expected to hit.
"""

from __future__ import annotations

import copy
import json
from collections import deque

from escape_room.contracts import describe_action, parse_action
from escape_room.environment import CLUE_REWARD, EXIT_REWARD, MansionEnv
from escape_room.world import ITEM_PLACEMENT, Direction


def _candidates() -> list[dict[str, object]]:
    keys = [i.id for items in ITEM_PLACEMENT.values() for i in items if i.type == "key"]
    actions: list[dict[str, object]] = [{"action": "inspect", "parameters": {}}]
    actions += [{"action": "move", "parameters": {"direction": d.value}} for d in Direction]
    actions += [{"action": "use", "parameters": {"object_id": k, "target_id": "inventory"}} for k in keys]
    actions += [
        {"action": "use", "parameters": {"object_id": k, "target_id": d.value}}
        for k in keys
        for d in Direction
    ]
    return actions


def best_routes(max_depth: int = 20) -> dict[int, list[str]]:
    """Shortest escaping route for each achievable reward (with no invalid proposals)."""
    actions = [parse_action(a) for a in _candidates()]
    start = MansionEnv()
    queue: deque[tuple[MansionEnv, list[str], int]] = deque([(start, [], 0)])
    seen = {json.dumps(start.internal_state(), sort_keys=True)}
    routes: dict[int, list[str]] = {}
    while queue:
        env, path, score = queue.popleft()
        if len(path) >= max_depth:
            continue
        for action in actions:
            if env.check(action) is not None:
                continue
            nxt = copy.deepcopy(env)
            result = nxt.step(action)
            new_path, new_score = [*path, describe_action(action)], score + result.reward
            if result.reached_exit:
                routes.setdefault(new_score, new_path)
                continue
            key = json.dumps(nxt.internal_state(), sort_keys=True)
            if key not in seen:
                seen.add(key)
                queue.append((nxt, new_path, new_score))
    return dict(sorted(routes.items(), reverse=True))


def max_reward() -> int:
    clues = sum(1 for items in ITEM_PLACEMENT.values() for i in items if i.type == "clue")
    return EXIT_REWARD + CLUE_REWARD * clues
