"""claim_rank_zero gives a 1-GPU run started on node k of a multi-node allocation its real W&B experiment."""


def test_claim_rank_zero_gives_a_single_process_run_its_wandb_experiment():
    from lightning.fabric.utilities.rank_zero import rank_zero_only
    from lightning.pytorch.loggers import WandbLogger
    from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import claim_rank_zero

    class Run:
        def __init__(self):
            self.summary = {}

    saved = rank_zero_only.rank
    try:
        rank_zero_only.rank = 3  # node 3's task of a multi-node allocation (SLURM_PROCID 3), world size 1
        run = Run()
        assert WandbLogger(experiment=run).experiment is not run  # the dummy: summary.update would fail
        claim_rank_zero(0)
        logger = WandbLogger(experiment=run)
        assert logger.experiment is run
        logger.experiment.summary.update({'training_state/state': 'complete'})
        assert run.summary == {'training_state/state': 'complete'}
    finally:
        rank_zero_only.rank = saved
