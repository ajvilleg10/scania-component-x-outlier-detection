"""Detector strategies: construction, tuning, training, scoring and persistence."""
from abc import ABC, abstractmethod
import copy
import time
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from scania_outliers.modeling.adapters import loader, compact
from scania_outliers.modeling.datasets import inspect_parquet_windows
from scania_outliers.modeling.model_factory import ModelFactory
from scania_outliers.modeling.training.trainer import TrainingConfig
from scania_outliers.modeling.training.detector_trainers import build_trainer
from scania_outliers.evaluation.positive_control import detector_scores_numpy
from scania_outliers.infrastructure.artifact_repository import ArtifactRepository
from scania_outliers.utils.reproducibility import set_global_seed


class DetectorStrategy(ABC):
    neural = False
    @abstractmethod
    def suggest(self, trial): ...
    @abstractmethod
    def fit(self, params, config, windows, parts, seed, epochs, **kwargs): ...
    @abstractmethod
    def scorer(self, obj, device): ...
    @abstractmethod
    def save(self, obj, directory): ...
    @abstractmethod
    def load(self, directory, params, config, metadata): ...


class NeuralStrategy(DetectorStrategy):
    neural = True
    def common(self, t):
        return dict(batch_size=t.suggest_categorical('batch_size',[64,128,256]),learning_rate=t.suggest_float('learning_rate',1e-5,3e-3,log=True),patience=t.suggest_categorical('patience',[5,10]),dropout=t.suggest_categorical('dropout',[0.,.1,.2]))

    def fit(self, params, config, windows, parts, seed, epochs, *, callback=None, checkpoint_path=None, checkpoint_identity=None):
        started=time.perf_counter(); set_global_seed(seed)
        c=copy.deepcopy(config); c['modeling'][self.name].update(params)
        info=inspect_parquet_windows(windows/'train')
        obj=ModelFactory.create(self.name,info['n_features'],info['window_size'],c)
        batch=params['batch_size']
        tr=build_trainer(self.name,obj,TrainingConfig(epochs=epochs,learning_rate=params['learning_rate'],batch_size=batch,patience=params['patience'],device=c['modeling']['device'],loss=params.get('loss','mse'),checkpoint_path=str(checkpoint_path) if checkpoint_path else None,checkpoint_identity=checkpoint_identity,epoch_callback=(lambda epoch, loss: callback(epoch,loss,obj)) if callback is not None else None))
        hist=tr.fit(loader(windows/'train',batch,seed=seed,shuffle=True),loader(windows/'validation',batch,parts['early']))
        hist['fit_elapsed_seconds']=time.perf_counter()-started
        return obj,hist

    def scorer(self,obj,device):
        return lambda x:detector_scores_numpy(obj,x,batch_size=64,device=device)

    def save(self,obj,directory):
        ArtifactRepository(directory).save_binary('model.pt',lambda path:torch.save(obj.state_dict(),path))

    def load(self,directory,params,config,metadata):
        c=copy.deepcopy(config); c['modeling'][self.name].update(params)
        obj=ModelFactory.create(self.name,len(metadata['selected_feature_cols']),metadata['window_size'],c)
        obj.load_state_dict(torch.load(ArtifactRepository(directory).path('model.pt'),map_location='cpu',weights_only=True))
        return obj


class LSTMStrategy(NeuralStrategy):
    name='lstm_autoencoder'
    def suggest(self,t):
        p=self.common(t); p.update(hidden_dim=t.suggest_categorical('hidden_dim',[64,128,256]),latent_dim=t.suggest_categorical('latent_dim',[32,64,128]),num_layers=t.suggest_categorical('num_layers',[1,2]),loss=t.suggest_categorical('loss',['mse','huber'])); return p


class USADStrategy(NeuralStrategy):
    name='usad'
    def suggest(self,t):
        p=self.common(t); p.update(hidden_dim=t.suggest_categorical('hidden_dim',[64,128,256]),latent_dim=t.suggest_categorical('latent_dim',[32,64,128]),alpha=t.suggest_categorical('alpha',[.3,.5,.7])); return p


class TransformerStrategy(NeuralStrategy):
    name='anomaly_transformer'
    def suggest(self,t):
        p=self.common(t); p.update(d_model=t.suggest_categorical('d_model',[32,64,128]),n_heads=t.suggest_categorical('n_heads',[2,4]),num_layers=t.suggest_categorical('num_layers',[1,2,3]),dim_feedforward=t.suggest_categorical('dim_feedforward',[64,128,256]),association_lambda=t.suggest_categorical('association_lambda',[.1,1.,3.])); return p


class IsolationStrategy(DetectorStrategy):
    name='isolation_forest'
    def suggest(self,t):
        return dict(n_estimators=t.suggest_categorical('n_estimators',[100,300,500]),max_samples=t.suggest_categorical('max_samples',[128,256,512]))

    def fit(self,params,config,windows,parts,seed,epochs,**kwargs):
        started=time.perf_counter(); set_global_seed(seed)
        rng=np.random.default_rng(seed); values=[]; keys=[]
        for x,_ in loader(windows/'train',512):
            a=compact(x.numpy()); values.append(a); keys.append(rng.random(len(a)))
            if sum(map(len,keys))>60000:
                a=np.concatenate(values); k=np.concatenate(keys); ix=np.argpartition(k,49999)[:50000]; values=[a[ix]]; keys=[k[ix]]
        a=np.concatenate(values); k=np.concatenate(keys); a=a[np.argsort(k)[:50000]]
        obj=IsolationForest(n_estimators=params['n_estimators'],max_samples=min(params['max_samples'],len(a)),random_state=seed,n_jobs=-1).fit(a)
        return obj,{'training_windows':len(a),'optimizer_steps':0,'fit_elapsed_seconds':time.perf_counter()-started}

    def scorer(self,obj,device):
        return lambda x:-obj.score_samples(compact(x))

    def save(self,obj,directory):
        import joblib
        ArtifactRepository(directory).save_binary('model.joblib',lambda path:joblib.dump(obj,path))

    def load(self,directory,params,config,metadata):
        import joblib
        return joblib.load(ArtifactRepository(directory).path('model.joblib'))


class DetectorFactory:
    _registry={cls.name:cls for cls in (LSTMStrategy,USADStrategy,TransformerStrategy,IsolationStrategy)}
    @classmethod
    def names(cls): return tuple(cls._registry)
    @classmethod
    def create(cls,name):
        try: return cls._registry[name]()
        except KeyError: raise ValueError(f'Unknown detector: {name}') from None
