import random



from core.grid import Grid
from core.state import State


class Agent:
    def __init__(self, name):
        self.name = name

    def choose_action(self, grid: Grid, state: State, depth: int) -> str | None:
        """Return a legal action, or None if state is terminal.

        Depth is the maximum number of individual turns (plies),
        including the action chosen at the root.
        """
        raise NotImplementedError


class RandomAgent(Agent):
    def __init__(self, seed=None):
        super().__init__('Random')
        self.rng = random.Random(seed)

    def choose_action(self, grid: Grid, state: State, depth: int) -> str | None:
        actions = grid.legal_actions(state)
        if not actions:
            return None
        return self.rng.choice(actions)


class MaxNAgent(Agent): # prvi agent za implementiranje
    def __init__(self):
        super().__init__('MaxN')

    def choose_action(self, grid: Grid, state: State, depth: int) -> str | None:
        if grid.is_terminal(state):
            return None

        player = state.current_player
        best_action = None
        best_value = None

        for action, successor in grid.get_successors(state):
            value = self.maxn(grid, successor, depth - 1)
            # > u slucaju jednakog ostaje prvi naslednik
            if best_value is None or value[player] > best_value[player]:
                best_value = value
                best_action = action

        return best_action

    def maxn(self, grid: Grid, state: State, depth: int) -> tuple[int, ...]:
        # da li je terminal stanje ili granica dubine -> rezultat je tuple
        if depth == 0 or grid.is_terminal(state):
            return state.scores

        player = state.current_player
        best_value = None

        for _, successor in grid.get_successors(state):
            value = self.maxn(grid, successor, depth - 1)
            if best_value is None or value[player] > best_value[player]:
                best_value = value

        return best_value
        #raise NotImplementedError('Implement MaxN')


class MinimaxAgent(Agent):
    def __init__(self):
        super().__init__('Minimax')

    def choose_action(self, grid: Grid, state: State, depth: int) -> str | None:
        if grid.is_terminal(state):
            return None

        ich = state.current_player
        best_action = None
        best_value = None

        for action, successor in grid.get_successors(state):
            value = self.minimax(grid, successor, depth - 1, ich)
            # opet > za jednako osta prvi naslednik
            if best_value is None or value > best_value:
                best_value = value
                best_action = action

        return best_action

    def evaluate(self, state: State, ich: int) -> int:
        # sub rezulatat: moj skore minu drg skor protivnika
        return state.scores[ich] - state.scores[1-ich]
        #raise NotImplementedError('Implement Minimax')

    def minimax(self, grid: Grid, state: State, depth: int, ich: int) -> int:
        if depth == 0 or grid.is_terminal(state):
            return self.evaluate(state, ich)

        if state.current_player == ich:
            # maks noud

            best = None
            for _, successor in grid.get_successors(state):
                value = self.minimax(grid, successor, depth - 1, ich)
                if best is None or value > best:
                    best = value

        else:
            # min nod
            best = None
            for _, successor in grid.get_successors(state):
                value = self.minimax(grid, successor, depth - 1, ich)
                if best is None or value < best:
                    best = value

        return best



class MinimaxAlphaBetaAgent(Agent):
    def __init__(self):
        super().__init__('MinimaxAlphaBeta')

    def choose_action(self, grid: Grid, state: State, depth: int) -> str | None:
        if grid.is_terminal(state):
            return None

        ich = state.current_player
        best_action = None
        best_value = None
        alpha = float('-inf')
        beta = float('inf')

        for action, successor in grid.get_successors(state):
            value = self.alfabeta(grid, successor, depth - 1, alpha, beta, ich)
            # kao i uvek > zbog jednako ostaje priv naslednik
            if best_value is None or value > best_value:
                best_value = value
                best_action = action
            alpha = max(alpha, best_value)

        return best_action

    def evaluate(self, state: State, ich: int) -> int:
        return state.scores[ich] - state.scores[1-ich]

    def alfabeta (self, grid: Grid, state: State, depth: int, alpha: float, beta: float, ich: int) -> float:
        if depth == 0 or grid.is_terminal(state):
            return self.evaluate(state, ich)

        if state.current_player == ich:
            # maks noud
            best = float("-inf")
            for _, successor in grid.get_successors(state):
                value = self.alfabeta(grid, successor, depth - 1, alpha, beta, ich)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break # beta odsecanje
        else:
            # min noud
            best = float("inf")
            for _, successor in grid.get_successors(state):
                value = self.alfabeta(grid, successor, depth - 1, alpha, beta, ich)
                best = min(best, value)
                beta = min(beta, best)
                if alpha >= beta:
                    break # alfa odsecanje
        return best
        #raise NotImplementedError('Implement MinimaxAlphaBeta')


class NegascoutAgent(Agent):
    def __init__(self):
        super().__init__('Negascout')

    def choose_action(self, grid: Grid, state: State, depth: int) -> str | None:
        if grid.is_terminal(state):
            return None

        best_action = None
        best_value = None
        alpha = float('-inf')
        beta = float('inf')
        for i ,(action, successor) in enumerate(grid.get_successors(state)):
            if i == 0:
                value = -self.negascout(grid, successor, depth - 1, -beta, -alpha)
            else:
                value = -self.negascout(grid, successor, depth - 1, -alpha - 1, -alpha)
                if alpha < value < beta:
                    value = -self.negascout(grid, successor, depth - 1, -beta, -alpha)
            # strogo pri izjednacenjavanju ostaje prvi naslednik
            if best_value is None or value > best_value:
                best_value = value
                best_action = action
            alpha = max(alpha, best_value)

        return best_action

    def evalue(self, state: State) -> int:
        # razlika rezutlata iz ugla igraca koji je na potezu u tom stanju
        p = state.current_player
        return state.scores[p] - state.scores[1-p]

    def negascout(self, grid: Grid, state: State, depth: int, alpha: float, beta: float) -> float:
        if depth == 0 or grid.is_terminal(state):
            return self.evalue(state)

        best = float("-inf")
        for i, (_, successor) in enumerate(grid.get_successors(state)):
            if i == 0:
                value = -self.negascout(grid, successor, depth - 1, -beta, -alpha)
            else:
                value = -self.negascout(grid, successor, depth - 1, -alpha - 1  , -alpha)
                if alpha < value < beta:
                    value = -self.negascout(grid, successor, depth - 1, -beta, -alpha)

            best = max(best, value)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

        #raise NotImplementedError('Implement NegaScout')


AGENTS = {'Random': RandomAgent, 'MaxN': MaxNAgent, 'Minimax': MinimaxAgent,
          'MinimaxAlphaBeta': MinimaxAlphaBetaAgent, 'Negascout': NegascoutAgent}


def create_agent(name, seed=None):
    if name == 'Human':
        return None
    return RandomAgent(seed) if name == 'Random' else AGENTS[name]()
