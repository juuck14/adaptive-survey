"""User--(question, alternative) graph and a configurable-hop PyTorch GNN.

Example in experiment.py::

    from data_loader import load_data
    from gnn import build_graph, UserItemGNN

    data = load_data(scenario="mmnl")
    graph = build_graph(data, context="transfer")
    graph = graph.with_user_history(0, question_indices=[0, 1], choices=[1, 2])
    model = UserItemGNN(hidden_dim=32, num_hops=2)
    embeddings = model(graph)  # user [N, 32], item [18 * 4, 32]
    logits = model.decode(graph, embeddings, user_indices=[0], question_indices=[2])
    probabilities = logits.softmax(dim=-1)  # [1, 4], A/B/C/NONE

build_graph includes ALL loaded users. By default only training answers become
edges; held-out users can read training item states but cannot write into them.
Use observed_masks to supply each split's actually revealed answers, and pass
context for independent context episodes as in the original experiment.
Before predicting a training user's unseen questions, replace that user's full
row with graph.with_user_history(...). Never leave the target answers in edges.

For a descriptive graph of every response, use include_all_responses=True.
To include all 400,832 respondents rather than the loader's default 540-person
cohort: load_data(train_size=None, val_size=0, test_size=0). Such a full-answer
graph is not an independent held-out prediction evaluation.

One revealed response defines four undirected relations: one CHOSEN and three
NOT_CHOSEN. Unobserved questions define NO relations. The graph stores these
losslessly as int8 choices [users, questions] (-1 = unobserved), rather than
materializing ~86.6 million edges for the full panel. Message passing evaluates
the same relation means in user chunks; iter_edges exports explicit edge batches.

One hop is ONE edge traversal. Both node types update synchronously from their
previous states. At hop 2, a user embedding can receive other reference users'
answers through shared item nodes. Hop weights are shared, so changing num_hops
does not change parameter count. No PyTorch Geometric dependency is required.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from data_loader import ALTERNATIVES, CONTEXTS, SPLIT_NAMES, SurveyData, load_data


CHOSEN, NOT_CHOSEN = 0, 1


def _indices(values, size: int, device: torch.device, label: str) -> Tensor:
    result = torch.as_tensor(values, device=device)
    if result.ndim != 1 or (result.numel() and result.dtype not in (torch.int32, torch.int64)):
        raise ValueError(f"{label} must be a one-dimensional integer sequence")
    result = result.long()
    if result.numel() and ((result < 0).any() or (result >= size).any()):
        raise ValueError(f"{label} contains an out-of-range index")
    return result


@dataclass(frozen=True)
class UserItemGraph:
    user_features: Tensor      # [N, 9]; UUID is metadata only
    item_features: Tensor      # [Q*4, 72] = full choice set 52 + own 13 + label 4 + context 3
    observed_choices: Tensor   # int8 [N, Q], -1 unobserved, 0..3 chosen alternative
    reference_users: Tensor    # bool [N]; only these users send messages into shared items
    context_ids: Tensor        # [Q], values 0..2
    question_columns: Tensor   # [Q], original data_loader task column indices
    user_uuids: tuple[str, ...]
    task_ids: tuple[str, ...]
    split_sizes: tuple[int, int, int]
    scenario: str
    context: str | None = None

    def __post_init__(self) -> None:
        n, q = len(self.user_uuids), len(self.task_ids)
        if (self.user_features.shape != (n, 9) or self.item_features.shape != (q * 4, 72)
                or self.observed_choices.shape != (n, q) or self.reference_users.shape != (n,)
                or self.context_ids.shape != (q,) or self.question_columns.shape != (q,)
                or sum(self.split_sizes) != n or not q):
            raise ValueError("Inconsistent user/item graph dimensions")
        if self.observed_choices.dtype != torch.int8 or self.reference_users.dtype != torch.bool:
            raise ValueError("Expected int8 observed choices and bool reference_users")
        if ((self.observed_choices < -1) | (self.observed_choices > 3)).any():
            raise ValueError("Choices must be -1 (unobserved) or 0..3")

    @property
    def num_users(self) -> int:
        return len(self.user_uuids)

    @property
    def num_questions(self) -> int:
        return len(self.task_ids)

    @property
    def num_items(self) -> int:
        return self.num_questions * 4

    @property
    def item_ids(self) -> tuple[tuple[str, str], ...]:
        return tuple((question, alternative) for question in self.task_ids for alternative in ALTERNATIVES)

    @property
    def num_responses(self) -> int:
        return int((self.observed_choices >= 0).sum().item())

    @property
    def num_edges(self) -> int:
        """Count undirected user--item relations; reverse arcs are implicit."""
        return self.num_responses * 4

    def users_in_split(self, name: str) -> Tensor:
        if name not in SPLIT_NAMES:
            raise ValueError(f"Unknown split: {name}")
        group = SPLIT_NAMES.index(name)
        start = sum(self.split_sizes[:group])
        return torch.arange(start, start + self.split_sizes[group], device=self.user_features.device)

    def to(self, device: str | torch.device) -> UserItemGraph:
        return replace(self, **{name: getattr(self, name).to(device) for name in (
            "user_features", "item_features", "observed_choices", "reference_users",
            "context_ids", "question_columns")})

    def mask_responses(self, observed_mask) -> UserItemGraph:
        """Return a new graph retaining only these already revealed responses."""
        mask = torch.as_tensor(observed_mask, device=self.observed_choices.device)
        if mask.dtype != torch.bool or mask.shape != self.observed_choices.shape:
            raise ValueError("observed_mask must be bool [num_users, num_questions]")
        return replace(self, observed_choices=self.observed_choices.masked_fill(~mask, -1))

    def with_user_history(self, user_index: int, question_indices, choices) -> UserItemGraph:
        """Clear ALL answers for this user, then install only the supplied history.

        Question indices are local to this graph (0..Q-1). This immutable update
        also works for counterfactual histories. No label-derived cache survives.
        """
        if type(user_index) is not int or not 0 <= user_index < self.num_users:
            raise ValueError("user_index is out of range")
        questions = _indices(question_indices, self.num_questions, self.observed_choices.device, "question_indices")
        answers = _indices(choices, 4, self.observed_choices.device, "choices")
        if len(questions) != len(answers) or len(questions.unique()) != len(questions):
            raise ValueError("History needs one choice per distinct question")
        revealed = self.observed_choices.clone()
        revealed[user_index] = -1
        revealed[user_index, questions] = answers.to(torch.int8)
        return replace(self, observed_choices=revealed)

    def iter_edges(self, chunk_size: int = 4096, *, bidirectional: bool = True) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield (edge_index [2,E], relation [E]) without allocating the full panel.

        Homogeneous indices: users 0..N-1, items N..N+Q*4-1. Relations are
        CHOSEN=0 / NOT_CHOSEN=1. These describe observed relations; the NN also
        applies reference_users to the user-to-item direction for inductive use.
        """
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        for start in range(0, self.num_users, chunk_size):
            answers = self.observed_choices[start:start + chunk_size]
            user, question = torch.where(answers >= 0)
            alternatives = torch.arange(4, device=answers.device).repeat(len(user))
            items = question.repeat_interleave(4) * 4 + alternatives
            relation = (alternatives != answers[user, question].repeat_interleave(4)).long()
            edges = torch.stack((user.repeat_interleave(4) + start, items + self.num_users))
            if bidirectional:
                edges = torch.cat((edges, edges.flip(0)), dim=1)
                relation = relation.repeat(2)
            yield edges, relation

    def summary(self) -> dict:
        responses = self.num_responses
        return {"scenario": self.scenario, "context": self.context,
                "users": self.num_users, "questions": self.num_questions, "items": self.num_items,
                "responses": responses, "chosen_relations": responses,
                "not_chosen_relations": responses * 3, "undirected_edges": responses * 4,
                "directed_arcs": responses * 8, "reference_users": int(self.reference_users.sum()),
                "choice_storage_bytes": self.observed_choices.numel()}


def build_graph(data: SurveyData, *, context: str | None = None,
                observed_masks: Mapping[str, np.ndarray | Tensor] | None = None,
                include_all_responses: bool = False,
                device: str | torch.device = "cpu") -> UserItemGraph:
    """Build nodes for every loaded split, with explicitly controlled answer edges.

    Default: train responses only; validation/test nodes have public profiles.
    observed_masks: bool [split_size, 54] for each supplied split; omitted splits
    have no edges. Reference users remain train-only. include_all_responses=True
    instead includes every split's answers and permits every user to send into
    items (a full descriptive graph, or a deliberately transductive experiment).

    Item order is question-major: item_index = local_question_index * 4 + choice.
    For context-filtered graphs, question_columns maps local indices back to the
    original 54 data columns. A relation is retained only when its whole question
    was observed; no negative edges are created for hidden questions.
    """
    if context is not None and context not in CONTEXTS:
        raise ValueError(f"Unknown context: {context}")
    if observed_masks is not None and (include_all_responses or set(observed_masks) - set(SPLIT_NAMES)):
        raise ValueError("Use known split masks or include_all_responses, not both")
    columns = np.arange(len(data.task_ids)) if context is None else data.task_indices(context)
    profiles, revealed, references = [], [], []
    for name in SPLIT_NAMES:
        group = getattr(data, name)
        if observed_masks is not None:
            supplied = observed_masks.get(name)
            if supplied is None:
                mask = np.zeros((len(group), len(data.task_ids)), dtype=bool)
            else:
                mask = supplied.detach().cpu().numpy() if isinstance(supplied, Tensor) else np.asarray(supplied)
                if mask.dtype != np.bool_ or mask.shape != group.choices.shape:
                    raise ValueError(f"{name} mask must be bool with shape {group.choices.shape}")
            mask = mask[:, columns]
        else:
            mask = np.full((len(group), len(columns)), include_all_responses or name == "train")
        answers = np.where(mask, group.choices[:, columns], -1).astype(np.int8)
        profiles.append(group.profile_features)
        revealed.append(answers)
        references.append(np.full(len(group), include_all_responses or name == "train", dtype=bool))
    attributes = torch.tensor(data.task_features[columns], dtype=torch.float32)
    q = len(columns)
    contexts = torch.tensor(data.context_ids[columns], dtype=torch.long)
    item_features = torch.cat((
        attributes.flatten(1).repeat_interleave(4, dim=0),  # full choice set, 52
        attributes.reshape(q * 4, 13),                    # own alternative, 13
        torch.eye(4).repeat(q, 1),                        # A/B/C/NONE, 4
        F.one_hot(contexts, 3).float().repeat_interleave(4, dim=0),  # context, 3
    ), dim=1)
    graph = UserItemGraph(
        torch.tensor(np.concatenate(profiles), dtype=torch.float32), item_features,
        torch.tensor(np.concatenate(revealed), dtype=torch.int8),
        torch.tensor(np.concatenate(references), dtype=torch.bool), contexts,
        torch.tensor(columns, dtype=torch.long),
        tuple(uuid for name in SPLIT_NAMES for uuid in getattr(data, name).uuids),
        tuple(data.task_ids[column] for column in columns),
        tuple(len(getattr(data, name)) for name in SPLIT_NAMES), data.scenario, context,
    )
    return graph if str(device) == "cpu" else graph.to(device)


@dataclass(frozen=True)
class GraphEmbeddings:
    users: Tensor  # [N, hidden_dim]
    items: Tensor  # [Q*4, hidden_dim]


class BipartiteMessagePassing(nn.Module):
    """One synchronous relational-mean hop, computed in bounded user chunks."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.item_to_user = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(2)])
        self.user_to_item = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(2)])
        self.user_update = nn.Sequential(nn.Linear(hidden_dim * 3 + 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.item_update = nn.Sequential(nn.Linear(hidden_dim * 3 + 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.user_norm = nn.LayerNorm(hidden_dim)
        self.item_norm = nn.LayerNorm(hidden_dim)

    def aggregate(self, graph: UserItemGraph, states: GraphEmbeddings,
                  chunk_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return four relation means plus user response counts and item degrees.

        If C is chosen adjacency and O observed user-question incidence, the
        NOT_CHOSEN sum is O @ sum_alternatives(X) - C @ X. This is exactly the
        explicit three-negative-edge sum, without storing those edge indices or
        expanding per-edge hidden vectors. No persistent label-derived cache.
        """
        users, items = states.users, states.items
        n, q, h = graph.num_users, graph.num_questions, users.shape[1]
        i_chosen, i_other = (layer(items) for layer in self.item_to_user)
        u_chosen, u_other = (layer(users) for layer in self.user_to_item)
        user_chosen, user_other, user_counts = [], [], []
        item_chosen = items.new_zeros((q * 4, h))
        item_other = items.new_zeros((q * 4, h))
        chosen_degree = items.new_zeros(q * 4)
        observed_degree = items.new_zeros(q)
        alternatives = torch.arange(4, device=users.device)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            answers = graph.observed_choices[start:end]
            observed = (answers >= 0).to(users.dtype)
            chosen = (answers.unsqueeze(-1) == alternatives).reshape(end - start, q * 4).to(users.dtype)
            counts = observed.sum(dim=1)
            user_chosen.append((chosen @ i_chosen) / counts.clamp_min(1).unsqueeze(1))
            user_other.append((observed @ i_other.reshape(q, 4, h).sum(dim=1) - chosen @ i_other)
                              / (counts * 3).clamp_min(1).unsqueeze(1))
            user_counts.append(counts)
            # Evaluation respondents read shared items but never modify them.
            reference = graph.reference_users[start:end].to(users.dtype).unsqueeze(1)
            ref_chosen = u_chosen[start:end] * reference
            ref_other = u_other[start:end] * reference
            item_chosen = item_chosen + chosen.T @ ref_chosen
            item_other = item_other + (observed.T @ ref_other).repeat_interleave(4, dim=0) - chosen.T @ ref_other
            chosen_degree = chosen_degree + (chosen * reference).sum(dim=0)
            observed_degree = observed_degree + (observed * reference).sum(dim=0)
        other_degree = (observed_degree.repeat_interleave(4) - chosen_degree).clamp_min(0)
        degrees = torch.stack((chosen_degree, other_degree), dim=1)
        return (torch.cat(user_chosen), torch.cat(user_other),
                item_chosen / chosen_degree.clamp_min(1).unsqueeze(1),
                item_other / other_degree.clamp_min(1).unsqueeze(1),
                torch.cat(user_counts), degrees)

    def forward(self, graph: UserItemGraph, states: GraphEmbeddings, chunk_size: int) -> GraphEmbeddings:
        user_chosen, user_other, item_chosen, item_other, counts, degrees = self.aggregate(graph, states, chunk_size)
        user_extra = torch.stack((counts.log1p(), (counts == 0).to(counts.dtype)), dim=1)
        # Both updates read old states; a hop never silently traverses two edges.
        users = self.user_norm(states.users + self.user_update(torch.cat((states.users, user_chosen, user_other, user_extra), dim=1)))
        items = self.item_norm(states.items + self.item_update(torch.cat((states.items, item_chosen, item_other, degrees.log1p()), dim=1)))
        return GraphEmbeddings(users, items)


class UserItemGNN(nn.Module):
    """Shared-weight relational MPNN with A/B/C/NONE utility decoder.

    forward(graph) returns node embeddings. decode(...) returns logits [B,4]
    for B paired (user_index, local_question_index) queries. choice_logits(...)
    combines both steps for a single query batch. Use cross_entropy on logits,
    or logits.softmax(-1) for choice probabilities. Mask targets BEFORE forward.
    """

    def __init__(self, hidden_dim: int = 32, num_hops: int = 2, chunk_size: int = 4096):
        super().__init__()
        for name, value in (("hidden_dim", hidden_dim), ("num_hops", num_hops), ("chunk_size", chunk_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.hidden_dim, self.num_hops, self.chunk_size = hidden_dim, num_hops, chunk_size
        # profile 9 + context 3 + log history length / empty-history flag 2
        self.user_encoder = nn.Sequential(nn.Linear(14, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.item_encoder = nn.Sequential(nn.Linear(72, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.message_passing = BipartiteMessagePassing(hidden_dim)
        # Both embeddings + own attributes 13 + alternative identity 4 + context 3
        self.utility = nn.Sequential(nn.Linear(hidden_dim * 2 + 20, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, graph: UserItemGraph, *, num_hops: int | None = None) -> GraphEmbeddings:
        hops = self.num_hops if num_hops is None else num_hops
        if type(hops) is not int or hops < 1:
            raise ValueError("num_hops must be a positive integer")
        if not graph.num_users:
            raise ValueError("Graph needs at least one user")
        device = graph.user_features.device
        if next(self.parameters()).device != device:
            raise ValueError("Move graph and model to the same device with .to(device)")
        counts = (graph.observed_choices >= 0).sum(dim=1).to(graph.user_features.dtype)
        context = graph.user_features.new_zeros((graph.num_users, 3))
        if graph.context is not None:
            context[:, CONTEXTS.index(graph.context)] = 1
        extra = torch.stack((counts.log1p(), (counts == 0).to(counts.dtype)), dim=1)
        states = GraphEmbeddings(
            self.user_encoder(torch.cat((graph.user_features, context, extra), dim=1)),
            self.item_encoder(graph.item_features),
        )
        for _ in range(hops):
            states = self.message_passing(graph, states, self.chunk_size)
        return states

    def decode(self, graph: UserItemGraph, states: GraphEmbeddings,
               user_indices: Sequence[int] | Tensor, question_indices: Sequence[int] | Tensor) -> Tensor:
        """Paired queries, local question indices; output [B,4] unnormalized logits."""
        device = states.users.device
        users = _indices(user_indices, graph.num_users, device, "user_indices")
        questions = _indices(question_indices, graph.num_questions, device, "question_indices")
        if users.shape != questions.shape:
            raise ValueError("Provide one question index per user query")
        items = questions.unsqueeze(1) * 4 + torch.arange(4, device=device)
        user_state = states.users[users].unsqueeze(1).expand(-1, 4, -1)
        # Static item feature tail contains own attributes, label and context.
        features = torch.cat((user_state, states.items[items], graph.item_features[items, 52:]), dim=-1)
        return self.utility(features).squeeze(-1)

    def choice_logits(self, graph: UserItemGraph, user_indices: Sequence[int] | Tensor,
                      question_indices: Sequence[int] | Tensor, *, num_hops: int | None = None) -> Tensor:
        return self.decode(graph, self(graph, num_hops=num_hops), user_indices, question_indices)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a survey graph and run an untrained GNN forward pass")
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--context", choices=CONTEXTS)
    parser.add_argument("--scenario", choices=("mnl", "mmnl"), default="mmnl")
    parser.add_argument("--all-data", action="store_true", help="Load every respondent, all assigned to train")
    parser.add_argument("--full-graph", action="store_true", help="Include every loaded split's answer relations")
    args = parser.parse_args()
    data = load_data(scenario=args.scenario, **({"train_size": None, "val_size": 0, "test_size": 0} if args.all_data else {}))
    graph = build_graph(data, context=args.context, include_all_responses=args.full_graph)
    model = UserItemGNN(hidden_dim=args.hidden_dim, num_hops=args.hops).eval()
    with torch.no_grad():
        states = model(graph)
        logits = model.decode(graph, states, [0], [0])
    print(json.dumps({"graph": graph.summary(), "hops": args.hops,
                      "user_embeddings": list(states.users.shape), "item_embeddings": list(states.items.shape),
                      "query_logits_shape": list(logits.shape), "trained": False}, indent=2))


if __name__ == "__main__":
    main()
