"""Atomic epoch checkpoints for trusted, local experiment artifacts.
Includes optimizer and RNG state; only resume an identical experimental identity.
"""
from pathlib import Path
import random
import numpy as np
import torch


def _loader_epoch(loader):
    return getattr(getattr(loader,'dataset',None),'epoch',None)


def restore(config,model,optimizers,train_loader,val_loader,history,best_state):
    path=Path(config.checkpoint_path) if config.checkpoint_path else None
    if not path or not path.exists():
        return 1,history,float('inf'),best_state,0,0.
    # Local trusted files only; RNG state requires full serialization.
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['identity']!=config.checkpoint_identity or state['epochs']!=config.epochs:
        raise RuntimeError('Checkpoint incompatible; start a new run')
    model.load_state_dict(state['model'])
    for opt,payload in zip(optimizers,state['optimizers']): opt.load_state_dict(payload)
    random.setstate(state['random']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda'] is not None: torch.cuda.set_rng_state_all(state['cuda'])
    for loader,key in [(train_loader,'train_epoch'),(val_loader,'val_epoch')]:
        if state.get(key) is not None: loader.dataset.epoch=state[key]
    next_epoch=config.epochs+1 if state['history']['early_stopping_triggered'] else state['epoch']+1
    print(f'[RESUMED] Compatible checkpoint {path}; next epoch={next_epoch}',flush=True)
    return next_epoch,state['history'],state['best_val'],state['best_state'],state['patience'],state['elapsed']


def save(config,model,optimizers,train_loader,val_loader,epoch,history,best_val,best_state,patience,elapsed):
    if not config.checkpoint_path: return
    path=Path(config.checkpoint_path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
    torch.save({'identity':config.checkpoint_identity,'epochs':config.epochs,'epoch':epoch,'model':model.state_dict(),'optimizers':[o.state_dict() for o in optimizers],'history':history,'best_val':best_val,'best_state':best_state,'patience':patience,'elapsed':elapsed,'random':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'train_epoch':_loader_epoch(train_loader),'val_epoch':_loader_epoch(val_loader)},tmp)
    tmp.replace(path)
