"""The two tracker checkpoint formats: train.fresh / curriculum dicts and train.lightning_fresh Lightning files."""


def contents(state):
    """(config, step, weights) of a loaded checkpoint of either format.

    train.fresh and the curriculum trainer save {'config', 'step', 'model', ...}; train.lightning_fresh saves a
    Lightning checkpoint whose 'state_dict' keys carry the wrapper's 'model.' prefix and whose plan config and
    update count sit under 'pilot'.
    """
    if 'pilot' in state:
        weights = {key.removeprefix('model.'): value for key, value in state['state_dict'].items()}
        return state['pilot']['config'], int(state['pilot']['step']), weights
    return state['config'], int(state.get('step', -1)), state['model']
