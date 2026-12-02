"""Detector service used by selection, fit and inference."""
import copy
from scania_outliers.modeling.strategies import DetectorFactory
from scania_outliers.modeling.optimization.search_space import suggest_parameters
from scania_outliers.infrastructure.identity import digest, code_identity
from scania_outliers.infrastructure.migration import LEGACY_CODE
from scania_outliers.infrastructure.run_state import raw_source_identity

def suggest(trial, model, base=None):
    return suggest_parameters(trial, DetectorFactory.create(model), base)


def fit_detector(model, p, c, windows, parts, seed, epochs, callback=None, checkpoint_path=None):
    strategy = DetectorFactory.create(model)
    identity = None
    if checkpoint_path and strategy.neural:
        resolved = copy.deepcopy(c)
        resolved['modeling'][model].update(p)
        identity = digest({'model':model,'params':p,'seed':seed,'epochs':epochs,'config':resolved,'parts':parts,'code':LEGACY_CODE if model=='lstm_autoencoder' else code_identity(),'raw':raw_source_identity(resolved)})
    return strategy.fit(p,c,windows,parts,seed,epochs,callback=callback,checkpoint_path=checkpoint_path,checkpoint_identity=identity)


def scorer(model,obj,device):
    import numpy as np
    score=DetectorFactory.create(model).scorer(obj,device)
    def checked(x):
        if not np.isfinite(x).all(): raise FloatingPointError("Nonfinite scoring inputs")
        values=score(x)
        if not np.isfinite(values).all(): raise FloatingPointError("Nonfinite detector scores")
        return values
    return checked
