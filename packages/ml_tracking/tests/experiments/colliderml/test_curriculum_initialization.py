import copy

import pytest
import torch
from ml_tracking.experiments.colliderml.initialization import initialize_weights


def configuration(vertices):
    return {
        "mode": "vanilla",
        "dim": 2,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "backend": "torch",
        "truth_scope": "standard",
        "scope": "complete_events",
        "cache": f"vertices-{vertices}/cache.json",
        "cache_config": {"queries": 2, "target_vertices": vertices},
    }


def test_transfer_preserves_fresh_optimizer_scheduler_and_rng(tmp_path):
    source = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(source.parameters(), lr=0.01)
    source(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model": source.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": 31,
            "config": configuration(1),
            "rng": torch.get_rng_state(),
        },
        checkpoint,
    )
    target = torch.nn.Linear(2, 2)
    fresh_optimizer = torch.optim.Adam(target.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.StepLR(fresh_optimizer, step_size=5)
    optimizer_before = copy.deepcopy(fresh_optimizer.state_dict())
    scheduler_before = copy.deepcopy(scheduler.state_dict())
    rng_before = torch.get_rng_state().clone()
    provenance = initialize_weights(target, checkpoint, configuration(6))
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in source.state_dict().items())
    assert fresh_optimizer.state_dict() == optimizer_before
    assert scheduler.state_dict() == scheduler_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert provenance["source_step"] == 31
    assert provenance["source_target_vertices"] == 1
    assert provenance["target_vertices"] == 6
    assert len(provenance["sha256"]) == 64


def test_wrong_architecture_does_not_mutate_destination(tmp_path):
    model = torch.nn.Linear(2, 2)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "config": configuration(1), "step": 1}, checkpoint)
    target = torch.nn.Linear(2, 2)
    before = copy.deepcopy(target.state_dict())
    config = configuration(6)
    config["mode"] = "hybrid"
    with pytest.raises(ValueError, match="matching mode"):
        initialize_weights(target, checkpoint, config)
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())


def paper_pair(tmp_path, source_queries=2, target_queries=5):
    from ml_tracking.experiments.colliderml.paper_model import build_model

    options = {"dim": 16, "encoder_layers": 1, "decoder_layers": 1, "backend": "torch"}
    torch.manual_seed(42)
    source = build_model(num_queries=source_queries, **options)
    source_config = {**configuration(1), **options, "contiguous_decoder_masks": False, "seed": 42}
    source_config["cache_config"]["queries"] = source_queries
    checkpoint = tmp_path / "paper.pt"
    torch.save({"model": source.state_dict(), "config": source_config, "step": 31}, checkpoint)
    target = build_model(num_queries=target_queries, **options)
    config = {**configuration(6), **options, "contiguous_decoder_masks": False, "seed": 42}
    config["cache_config"]["queries"] = target_queries
    return source, target, checkpoint, config


def test_paper_query_expansion_preserves_weights_fresh_rows_and_rng(tmp_path):
    source, target, checkpoint, config = paper_pair(tmp_path)
    fresh = target.decoder.initial_queries.detach().clone()
    rng = torch.get_rng_state().clone()
    provenance = initialize_weights(target, checkpoint, config, expand_queries=True)
    assert torch.equal(target.decoder.initial_queries[:2], source.decoder.initial_queries)
    assert torch.equal(target.decoder.initial_queries[2:], fresh[2:])
    assert torch.equal(torch.get_rng_state(), rng)
    assert provenance["query_expansion"]["target_queries"] == 5
    assert provenance["query_expansion"]["prediction_equivalence"] is False
    for key, value in source.state_dict().items():
        if key != "decoder.initial_queries":
            assert torch.equal(value, target.state_dict()[key])


@pytest.mark.parametrize(("source_queries", "target_queries", "explicit"), [(2, 5, False), (5, 2, True)])
def test_implicit_expansion_and_shrinking_are_rejected(tmp_path, source_queries, target_queries, explicit):
    _, target, checkpoint, config = paper_pair(tmp_path, source_queries, target_queries)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="query capacity"):
        initialize_weights(target, checkpoint, config, expand_queries=explicit)
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())


def test_other_shape_mismatch_rejected_before_any_weights_change(tmp_path):
    _, target, checkpoint, config = paper_pair(tmp_path)
    state = torch.load(checkpoint, weights_only=False)
    key = next(
        key
        for key, value in state["model"].items()
        if key != "decoder.initial_queries" and value.ndim > 0 and value.shape[0] > 1
    )
    state["model"][key] = state["model"][key][:1]
    torch.save(state, checkpoint)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match="tensor shapes differ"):
        initialize_weights(target, checkpoint, config, expand_queries=True)
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())
