from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from game import board as board_mod
from game import enums
from game.game_map import prob_feel, prob_hear


Direction = enums.Direction
MoveType = enums.MoveType
Board = board_mod.Board


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass
class MoveEvaluation:
    move: Tuple[Direction, MoveType]
    dest: Tuple[int, int]
    score: float
    risk: float
    mobility: float


class TrapProbabilityTracker:
    """Maintains Bayesian probability maps for both trapdoors."""

    def __init__(self, board: Board):
        self.size = board.game_map.MAP_SIZE
        self.base_prior = self._build_weight_matrix()
        self.epsilon = 1e-9
        self.beliefs: Dict[int, np.ndarray] = {
            0: self._prior_for_parity(0),
            1: self._prior_for_parity(1),
        }
        self.safe_cells: Dict[int, set[Tuple[int, int]]] = {0: set(), 1: set()}
        self.confirmed: Dict[int, Optional[Tuple[int, int]]] = {0: None, 1: None}

    def _build_weight_matrix(self) -> np.ndarray:
        weights = np.zeros((self.size, self.size), dtype=float)
        if self.size >= 4:
            weights[2 : self.size - 2, 2 : self.size - 2] = 1.0
        if self.size >= 6:
            weights[3 : self.size - 3, 3 : self.size - 3] = 2.0
        weights[weights == 0] = 0.05
        return weights

    def _prior_for_parity(self, parity: int) -> np.ndarray:
        mask = np.fromfunction(
            lambda x, y: ((x + y) % 2 == parity), (self.size, self.size), dtype=int
        )
        prior = self.base_prior * mask
        total = prior.sum()
        if total <= self.epsilon:
            prior = mask.astype(float)
            total = max(prior.sum(), self.epsilon)
        return prior / total

    def integrate_board_state(self, board: Board):
        for loc in board.eggs_player:
            self.mark_safe(loc)
        for loc in board.turds_player:
            self.mark_safe(loc)
        for loc in board.eggs_enemy:
            self.mark_safe(loc)
        for loc in board.turds_enemy:
            self.mark_safe(loc)
        for trap in getattr(board, "found_trapdoors", set()):
            self._collapse_to(trap)

    def update(
        self,
        sensor_data: Sequence[Tuple[bool, bool]],
        current_loc: Tuple[int, int],
        board: Board,
    ):
        self.integrate_board_state(board)
        if current_loc not in getattr(board, "found_trapdoors", set()):
            self.mark_safe(current_loc)

        for parity in (0, 1):
            if self.confirmed[parity] is not None:
                continue
            heard, felt = self._sensor_for_parity(sensor_data, parity)
            belief = self.beliefs[parity]
            updated = np.zeros_like(belief)
            for x in range(self.size):
                for y in range(self.size):
                    if (x + y) % 2 != parity:
                        continue
                    if (x, y) in self.safe_cells[parity]:
                        continue
                    likelihood = self._likelihood((x, y), current_loc, heard, felt)
                    updated[x, y] = belief[x, y] * likelihood
            total = updated.sum()
            if total <= self.epsilon:
                updated = belief * 0.5 + self._prior_for_parity(parity) * 0.5
                for safe in self.safe_cells[parity]:
                    updated[safe[0], safe[1]] = 0.0
                total = max(updated.sum(), self.epsilon)
            self.beliefs[parity] = updated / total

    def _sensor_for_parity(
        self, sensor_data: Sequence[Tuple[bool, bool]], parity: int
    ) -> Tuple[bool, bool]:
        if parity < len(sensor_data):
            return sensor_data[parity]
        return (False, False)

    def _likelihood(
        self,
        trap_loc: Tuple[int, int],
        current_loc: Tuple[int, int],
        heard: bool,
        felt: bool,
    ) -> float:
        dx = abs(trap_loc[0] - current_loc[0])
        dy = abs(trap_loc[1] - current_loc[1])
        hear_p = prob_hear(dx, dy)
        feel_p = prob_feel(dx, dy)
        likelihood = (hear_p if heard else (1.0 - hear_p))
        likelihood *= (feel_p if felt else (1.0 - feel_p))
        return max(self.epsilon, likelihood)

    def _collapse_to(self, loc: Tuple[int, int]):
        parity = (loc[0] + loc[1]) % 2
        collapsed = np.zeros_like(self.beliefs[parity])
        collapsed[loc[0], loc[1]] = 1.0
        self.beliefs[parity] = collapsed
        self.confirmed[parity] = loc

    def mark_safe(self, loc: Tuple[int, int]):
        if not self._in_bounds(loc):
            return
        parity = (loc[0] + loc[1]) % 2
        if self.confirmed[parity] == loc:
            return
        if loc in self.safe_cells[parity]:
            return
        self.safe_cells[parity].add(loc)
        self.beliefs[parity][loc[0], loc[1]] = 0.0
        self._renormalize(parity)

    def _renormalize(self, parity: int):
        total = self.beliefs[parity].sum()
        if total <= self.epsilon:
            refreshed = self._prior_for_parity(parity)
            for loc in self.safe_cells[parity]:
                refreshed[loc[0], loc[1]] = 0.0
            total = max(refreshed.sum(), self.epsilon)
            self.beliefs[parity] = refreshed / total
        else:
            self.beliefs[parity] /= total

    def _in_bounds(self, loc: Tuple[int, int]) -> bool:
        return 0 <= loc[0] < self.size and 0 <= loc[1] < self.size

    def risk_at(self, loc: Tuple[int, int]) -> float:
        if not self._in_bounds(loc):
            return 0.0
        parity = (loc[0] + loc[1]) % 2
        confirmed = self.confirmed[parity]
        if confirmed is not None:
            return 1.0 if confirmed == loc else 0.0
        return float(self.beliefs[parity][loc[0], loc[1]])

    def is_resolved(self, parity: int) -> bool:
        return self.confirmed[parity] is not None

    def max_risk(self, parity: int) -> float:
        if self.confirmed[parity] is not None:
            return 1.0
        return float(np.max(self.beliefs[parity]))

    def suspected_trap(self, parity: int) -> Optional[Tuple[int, int]]:
        if self.confirmed[parity] is not None:
            return self.confirmed[parity]
        belief = self.beliefs[parity]
        idx = np.unravel_index(np.argmax(belief), belief.shape)
        return (int(idx[0]), int(idx[1]))


class PlayerAgent:
    """
    Tournament-ready agent with probabilistic trap avoidance, greedy scoring, and
    mobility-aware heuristics.
    """

    TRAP_PENALTY_WEIGHT = 70.0
    LOOP_PENALTY = 0.35
    CENTER_WEIGHT = 0.55
    MOBILITY_WEIGHT = 0.15
    CORNER_TARGET_BONUS = 0.8
    SEARCH_TIME_BUFFER = 2.5
    ENEMY_MOVE_SAMPLE = 6
    POSITION_WEIGHT = 0.55
    QUIESCENCE_MAX_DEPTH = 2
    TT_MAX_SIZE = 6000

    def __init__(self, board: Board, time_left: Callable[[], float]):
        self.map_size = board.game_map.MAP_SIZE
        self.corners = [
            (0, 0),
            (0, self.map_size - 1),
            (self.map_size - 1, 0),
            (self.map_size - 1, self.map_size - 1),
        ]
        self.spawn = board.chicken_player.get_spawn()
        self.player_parity = board.chicken_player.even_chicken
        self.enemy_parity = 1 - self.player_parity
        self.turn_index = 0
        self.random = random.Random(2025)
        self.trap_tracker = TrapProbabilityTracker(board)
        self.visits: Dict[Tuple[int, int], int] = {}
        self.recent_positions: deque[Tuple[int, int]] = deque(maxlen=8)
        self.enemy_last_loc = board.chicken_enemy.get_location()
        self.last_move: Optional[Tuple[Direction, MoveType]] = None
        self.transposition_table: Dict[
            Tuple, Tuple[int, float, Optional[Tuple[Direction, MoveType]]]
        ] = {}

    def play(
        self,
        board: Board,
        sensor_data: Sequence[Tuple[bool, bool]],
        time_left: Callable[[], float],
    ) -> Tuple[Direction, MoveType]:
        self.turn_index += 1
        current_loc = board.chicken_player.get_location()
        self._record_visit(current_loc)
        self.trap_tracker.update(sensor_data, current_loc, board)

        valid_moves = self._legal_moves(board)
        if not valid_moves:
            return (Direction.UP, MoveType.PLAIN)

        remaining_time = time_left()
        if remaining_time > 1.5:
            move = self._minimax_planner(board, time_left)
            if move is None:
                move = self._select_move(board, valid_moves, time_left)
        else:
            move = self._greedy_move(board, valid_moves)

        self.last_move = move
        self.enemy_last_loc = board.chicken_enemy.get_location()
        return move

    def _record_visit(self, loc: Tuple[int, int]):
        self.visits[loc] = self.visits.get(loc, 0) + 1
        self.recent_positions.append(loc)

    def _legal_moves(self, board: Board) -> List[Tuple[Direction, MoveType]]:
        moves = board.get_valid_moves()
        unique = []
        seen = set()
        for mv in moves:
            if mv not in seen:
                unique.append(mv)
                seen.add(mv)
        return unique

    def _select_move(
        self,
        board: Board,
        moves: List[Tuple[Direction, MoveType]],
        time_left: Callable[[], float],
    ) -> Tuple[Direction, MoveType]:
        remaining_time = time_left()
        allow_forecast = remaining_time > 2.0 and len(moves) <= 12
        evaluations: List[MoveEvaluation] = []

        for move in moves:
            evaluations.append(self._evaluate_move(board, move, allow_forecast))

        evaluations.sort(key=lambda ev: (ev.score, -ev.risk), reverse=True)
        if not evaluations:
            return self._greedy_move(board, moves)

        for ev in evaluations:
            threshold = self._risk_threshold_for(ev.dest, board)
            if ev.risk <= threshold:
                return ev.move

        safest = min(evaluations, key=lambda ev: ev.risk)
        return safest.move

    def _risk_threshold_for(self, loc: Tuple[int, int], board: Board) -> float:
        parity = (loc[0] + loc[1]) % 2
        if self.trap_tracker.is_resolved(parity):
            confirmed = self.trap_tracker.suspected_trap(parity)
            return 0.0 if confirmed == loc else 0.95
        base = 0.2 if parity == self.player_parity else 0.25
        if board.turns_left_player <= 5:
            base += 0.25
        if self.turn_index > 25:
            base += 0.1
        if len(self.recent_positions) > 5 and len(set(self.recent_positions)) <= 3:
            base += 0.1
        return min(0.7, base)

    def _evaluate_move(
        self,
        board: Board,
        move: Tuple[Direction, MoveType],
        allow_forecast: bool,
    ) -> MoveEvaluation:
        direction, move_type = move
        current_loc = board.chicken_player.get_location()
        dest = board.chicken_player.get_next_loc(direction)
        risk = self.trap_tracker.risk_at(dest)
        egg_score = self._egg_value(board, move_type, current_loc)
        turd_score = self._turd_value(board, move_type, current_loc)
        positional = self._positional_value(dest)
        loop_penalty = -self.LOOP_PENALTY * (self.visits.get(dest, 0))
        enemy_pressure = self._enemy_pressure(board, dest)
        trap_penalty = -risk * self._trap_penalty_weight(board, dest)
        forward_bias = self._forward_bias(current_loc, dest)
        mobility = 0.0
        if allow_forecast:
            mobility = self._future_mobility(board, move)
        safety_bonus = max(0.0, 0.4 - risk * 2.0)
        score = (
            egg_score
            + turd_score
            + positional * self.CENTER_WEIGHT
            + loop_penalty
            + enemy_pressure
            + trap_penalty
            + forward_bias
            + safety_bonus
            + mobility * self.MOBILITY_WEIGHT
        )
        return MoveEvaluation(move, dest, score, risk, mobility)

    def _search(
        self,
        board: Board,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        time_left: Callable[[], float],
    ) -> Tuple[float, Optional[Tuple[Direction, MoveType]]]:
        if depth == 0 or time_left() < 0.2:
            return self._quiescence(board, alpha, beta, maximizing, time_left, 0)

        moves = board.get_valid_moves()
        if not moves:
            return self._position_score(board), None

        tt_move = None
        tt_key = self._state_signature(board, depth, maximizing)
        if tt_key in self.transposition_table:
            stored_depth, stored_value, stored_move = self.transposition_table[tt_key]
            if stored_depth >= depth:
                return stored_value, stored_move
            tt_move = stored_move

        if maximizing:
            best_value = -float("inf")
            best_move = None
            ordered_moves = self._order_moves(board, moves, True, tt_move)
            for mv in ordered_moves:
                child = board.forecast_move(mv[0], mv[1])
                if child is None:
                    continue
                child.reverse_perspective()
                value, _ = self._search(child, depth - 1, alpha, beta, False, time_left)
                if value > best_value:
                    best_value = value
                    best_move = mv
                alpha = max(alpha, best_value)
                if beta <= alpha:
                    break
            result = (best_value, best_move)
        else:
            worst_value = float("inf")
            best_move = None
            ordered_moves = self._order_moves(board, moves, False, tt_move)
            for mv in ordered_moves:
                child = board.forecast_move(mv[0], mv[1])
                if child is None:
                    continue
                child.reverse_perspective()
                value, _ = self._search(child, depth - 1, alpha, beta, True, time_left)
                if value < worst_value:
                    worst_value = value
                    best_move = mv
                beta = min(beta, worst_value)
                if beta <= alpha:
                    break
            result = (worst_value, best_move)
        self._store_tt_entry(tt_key, depth, result[0], result[1])
        return result

    def _minimax_planner(
        self, board: Board, time_left: Callable[[], float]
    ) -> Optional[Tuple[Direction, MoveType]]:
        best_move = None
        depth = 1
        while time_left() > 1.0 and depth <= 4:
            value, mv = self._search(
                board, depth, -float("inf"), float("inf"), True, time_left
            )
            if mv is not None:
                best_move = mv
            depth += 1
        return best_move

    def _position_score(self, board: Board) -> float:
        my_loc = board.chicken_player.get_location()
        enemy_loc = board.chicken_enemy.get_location()
        egg_diff = (
            board.chicken_player.get_eggs_laid() - board.chicken_enemy.get_eggs_laid()
        )
        mobility = len(board.get_valid_moves())
        trap_penalty = self.trap_tracker.risk_at(my_loc) * self.TRAP_PENALTY_WEIGHT
        center_pull = 1.0 - self._normalized_center_distance(my_loc)
        corner_pull = self._corner_pull(my_loc)
        enemy_gap = max(0, 6 - manhattan(my_loc, enemy_loc))
        turd_diff = (
            board.chicken_player.get_turds_left()
            - board.chicken_enemy.get_turds_left()
        )
        spawn_distance = manhattan(my_loc, self.spawn)

        if board.turns_left_player <= 6:
            score = egg_diff * 10.0
            score += mobility * 0.8
            score -= self.trap_tracker.risk_at(my_loc) * 120
        else:
            score = egg_diff * 6.0
            score += mobility * 0.45

        score += center_pull * 1.5
        score += corner_pull * 1.1
        score += turd_diff * 0.3
        score -= trap_penalty
        score -= 0.15 * self.visits.get(my_loc, 0)
        score -= 0.05 * spawn_distance
        score -= enemy_gap * 0.6
        return score

    def _enemy_move_priority(
        self, enemy_board: Board, move: Tuple[Direction, MoveType]
    ) -> float:
        dest = enemy_board.chicken_player.get_next_loc(move[0])
        our_loc = enemy_board.chicken_enemy.get_location()
        dist = manhattan(dest, our_loc)
        trap_risk = self.trap_tracker.risk_at(dest)
        priority = (8 - min(dist, 8)) - trap_risk * 5.0
        if move[1] == MoveType.EGG:
            priority += 1.5
        return priority

    def _trap_penalty_weight(self, board: Board, dest: Tuple[int, int]) -> float:
        parity = (dest[0] + dest[1]) % 2
        urgency = 1.0
        if board.turns_left_player <= 4:
            urgency = 0.6
        if parity == self.player_parity:
            urgency *= 1.1
        return self.TRAP_PENALTY_WEIGHT * urgency

    def _egg_value(
        self, board: Board, move_type: MoveType, current_loc: Tuple[int, int]
    ) -> float:
        if move_type != MoveType.EGG:
            return 0.0
        spawn_block_penalty = (
            -2.0 if current_loc == self.spawn and not self._spawn_safe_to_block(board) else 0.0
        )
        base = 1.2
        if current_loc in self.corners:
            base += board.game_map.CORNER_REWARD - 1
        revisit_penalty = -0.4 * max(0, self.visits.get(current_loc, 0) - 1)
        return base + spawn_block_penalty + revisit_penalty

    def _spawn_safe_to_block(self, board: Board) -> bool:
        traps_known = all(self.trap_tracker.is_resolved(p) for p in (0, 1))
        late_game = board.turns_left_player <= 5
        return traps_known or late_game

    def _turd_value(
        self, board: Board, move_type: MoveType, current_loc: Tuple[int, int]
    ) -> float:
        if move_type != MoveType.TURD:
            return 0.0
        if current_loc == self.spawn:
            return -2.5
        enemy_loc = board.chicken_enemy.get_location()
        dist = manhattan(current_loc, enemy_loc)
        corridor_bonus = 0.5 if self._is_corridor(current_loc) else 0.0
        defense_bonus = max(0, 3 - dist) * 0.6
        center_pressure = 0.4 * (1.0 - self._normalized_center_distance(current_loc))
        return corridor_bonus + defense_bonus + center_pressure

    def _positional_value(self, loc: Tuple[int, int]) -> float:
        center_score = 1.0 - self._normalized_center_distance(loc)
        corner_pull = self._corner_pull(loc)
        return 0.7 * center_score + self.CORNER_TARGET_BONUS * corner_pull

    def _normalized_center_distance(self, loc: Tuple[int, int]) -> float:
        center = (self.map_size - 1) / 2.0
        dist = abs(loc[0] - center) + abs(loc[1] - center)
        return min(1.0, dist / (self.map_size))

    def _corner_pull(self, loc: Tuple[int, int]) -> float:
        best = min(manhattan(loc, corner) for corner in self.corners)
        return max(0.0, (self.map_size - best) / (self.map_size * 1.5))

    def _enemy_pressure(self, board: Board, dest: Tuple[int, int]) -> float:
        enemy_loc = board.chicken_enemy.get_location()
        dist = manhattan(dest, enemy_loc)
        if dist <= 1:
            return -3.5
        if dist == 2:
            return -1.2
        if dist >= 5:
            return 0.4
        return 0.0

    def _forward_bias(
        self, current_loc: Tuple[int, int], dest: Tuple[int, int]
    ) -> float:
        # Encourage movement toward opponent's half to find corner opportunities.
        delta = abs(dest[0] - (self.map_size - 1 - current_loc[0]))
        return -0.1 * delta

    def _future_mobility(
        self, board: Board, move: Tuple[Direction, MoveType]
    ) -> float:
        forecast = board.forecast_move(move[0], move[1])
        if forecast is None:
            return -3.0
        options = forecast.get_valid_moves()
        if not options:
            return -3.5
        safe_options = 0
        future_loc = forecast.chicken_player.get_location()
        for direction, _ in options:
            next_loc = forecast.chicken_player.get_next_loc(direction, future_loc)
            if self.trap_tracker.risk_at(next_loc) < 0.25:
                safe_options += 1
        return safe_options

    def _greedy_move(
        self, board: Board, moves: Sequence[Tuple[Direction, MoveType]]
    ) -> Tuple[Direction, MoveType]:
        best_score = -float("inf")
        best_move = moves[0]
        current_loc = board.chicken_player.get_location()
        for mv in moves:
            dest = board.chicken_player.get_next_loc(mv[0])
            risk = self.trap_tracker.risk_at(dest)
            score = (
                self._egg_value(board, mv[1], current_loc)
                + self._turd_value(board, mv[1], current_loc)
                - risk * self.TRAP_PENALTY_WEIGHT
            )
            if score > best_score:
                best_score = score
                best_move = mv
        return best_move

    def _is_corridor(self, loc: Tuple[int, int]) -> bool:
        return 2 <= loc[0] <= self.map_size - 3 and 2 <= loc[1] <= self.map_size - 3

    def _state_signature(self, board: Board, depth: int, maximizing: bool) -> Tuple:
        return (
            board.chicken_player.get_location(),
            board.chicken_enemy.get_location(),
            tuple(sorted(board.eggs_player)),
            tuple(sorted(board.eggs_enemy)),
            tuple(sorted(board.turds_player)),
            tuple(sorted(board.turds_enemy)),
            board.turns_left_player,
            board.turns_left_enemy,
            depth,
            maximizing,
        )

    def _store_tt_entry(
        self,
        key: Tuple,
        depth: int,
        value: float,
        move: Optional[Tuple[Direction, MoveType]],
    ):
        self.transposition_table[key] = (depth, value, move)
        if len(self.transposition_table) > self.TT_MAX_SIZE:
            try:
                old_key = next(iter(self.transposition_table))
                if old_key != key:
                    self.transposition_table.pop(old_key, None)
            except StopIteration:
                pass

    def _order_moves(
        self,
        board: Board,
        moves: List[Tuple[Direction, MoveType]],
        maximizing: bool,
        preferred: Optional[Tuple[Direction, MoveType]] = None,
    ) -> List[Tuple[Direction, MoveType]]:
        def sorter(mv):
            return self._move_order_score(board, mv)

        ordered = sorted(moves, key=sorter, reverse=maximizing)
        if preferred and preferred in ordered:
            ordered.remove(preferred)
            ordered.insert(0, preferred)
        return ordered

    def _move_order_score(
        self, board: Board, move: Tuple[Direction, MoveType]
    ) -> float:
        eval_result = self._evaluate_move(board, move, allow_forecast=False)
        # bias eggs and turds a bit so they get searched earlier
        bonus = 0.5 if move[1] == MoveType.EGG else (0.3 if move[1] == MoveType.TURD else 0.0)
        return eval_result.score + bonus

    def _quiescence(
        self,
        board: Board,
        alpha: float,
        beta: float,
        maximizing: bool,
        time_left: Callable[[], float],
        depth: int,
    ) -> Tuple[float, Optional[Tuple[Direction, MoveType]]]:
        stand_pat = self._position_score(board)
        if maximizing:
            if stand_pat >= beta:
                return stand_pat, None
            alpha = max(alpha, stand_pat)
        else:
            if stand_pat <= alpha:
                return stand_pat, None
            beta = min(beta, stand_pat)

        if (
            depth >= self.QUIESCENCE_MAX_DEPTH
            or self._is_quiet(board)
            or time_left() < 0.15
        ):
            return stand_pat, None

        candidate_moves = self._tactical_moves(board)
        if not candidate_moves:
            return stand_pat, None

        if maximizing:
            value = stand_pat
            best_move = None
            for mv in candidate_moves:
                child = board.forecast_move(mv[0], mv[1])
                if child is None:
                    continue
                child.reverse_perspective()
                child_value, _ = self._quiescence(
                    child, alpha, beta, False, time_left, depth + 1
                )
                if child_value > value:
                    value = child_value
                    best_move = mv
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
            return value, best_move
        else:
            value = stand_pat
            best_move = None
            for mv in candidate_moves:
                child = board.forecast_move(mv[0], mv[1])
                if child is None:
                    continue
                child.reverse_perspective()
                child_value, _ = self._quiescence(
                    child, alpha, beta, True, time_left, depth + 1
                )
                if child_value < value:
                    value = child_value
                    best_move = mv
                beta = min(beta, value)
                if beta <= alpha:
                    break
            return value, best_move

    def _is_quiet(self, board: Board) -> bool:
        my_loc = board.chicken_player.get_location()
        enemy_loc = board.chicken_enemy.get_location()
        if manhattan(my_loc, enemy_loc) <= 1:
            return False
        if self.trap_tracker.risk_at(my_loc) > 0.2:
            return False
        if board.chicken_enemy.get_turds_left() > 0 and manhattan(my_loc, enemy_loc) <= 3:
            return False
        return True

    def _tactical_moves(self, board: Board) -> List[Tuple[Direction, MoveType]]:
        moves = board.get_valid_moves()
        enemy_loc = board.chicken_enemy.get_location()
        tactical = []
        for mv in moves:
            dest = board.chicken_player.get_next_loc(mv[0])
            if mv[1] != MoveType.PLAIN:
                tactical.append(mv)
            elif manhattan(dest, enemy_loc) <= 2:
                tactical.append(mv)
        if not tactical:
            # fall back to top few heuristic moves
            scored = sorted(
                moves,
                key=lambda mv: self._move_order_score(board, mv),
                reverse=True,
            )
            return scored[:3]
        return tactical

