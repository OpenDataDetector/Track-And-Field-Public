"""Oracle edge scores on the existing module-map graph."""

from pathlib import Path


def set_truth_scores(graph) -> None:
    import torch

    labels = getattr(graph, "edge_y", None)
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1:
        raise ValueError("edge_y must be a one-dimensional tensor of binary truth labels")
    if labels.shape[0] != graph.edge_index.shape[1]:
        raise ValueError("edge_y must have one truth label per edge_index column")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("edge_y must contain only binary truth labels (0 or 1)")
    graph.edge_scores = labels.to(dtype=torch.float32).clone()


def write_truth_graphs(input_dir: Path, output_dir: Path) -> None:
    from acorn.utils.loading_utils import load_datafiles_in_dir, load_pyg, save_pyg

    paths = load_datafiles_in_dir(str(input_dir), data_name=None, data_num=None)
    for path in paths:
        graph = load_pyg(path, map_location="cpu", weights_only=False)
        try:
            set_truth_scores(graph)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        # Match GNN batching: Acorn's track writer reads event_id[0].
        if isinstance(graph.event_id, (str, int)):
            graph.event_id = [graph.event_id]
        destination = output_dir / Path(path).relative_to(input_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_pyg(graph, str(destination))
