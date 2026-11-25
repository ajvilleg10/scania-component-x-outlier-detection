"""One small smoke profile; not scientific evidence."""
import copy, random
from scania_outliers.preprocessing.preparation import prepare
from scania_outliers.data.partitions import labels
from scania_outliers.modeling.adapters import eligible_ids, last_windows
from scania_outliers.modeling.detector_service import fit_detector, scorer
from scania_outliers.evaluation.synthetic_proxy import synthetic_objective
from scania_outliers.infrastructure.identity import read, dump

def technical_parameters(base):
    smoke=base.get('smoke',{})
    size=int(smoke.get('window_size',5)); stride=int(smoke.get('stride',1)); batch=int(smoke.get('batch_size',32))
    if size<2 or not 1<=stride<=size or batch<1: raise ValueError('Invalid smoke window, stride or batch size')
    return {'window_size':size,'stride':stride,'clip':'none','scaler':'scalar_robust','delta':True,'representation':'levels',
       'batch_size':batch,'learning_rate':.001,'patience':2,'hidden_dim':32,'latent_dim':16,'dropout':.1,'num_layers':1,
       'alpha':.5,'d_model':32,'n_heads':2,'dim_feedforward':64,'association_lambda':1.,'n_estimators':100,'max_samples':128,'loss':'mse'}


def technical(base,root,model,epochs,seed):
    if epochs<1: raise ValueError('Positive epoch budget required')
    p=technical_parameters(base)
    base=copy.deepcopy(base); base['execution']['technical_eligible_only']=True
    c,w,meta=prepare(base,p,root)
    ref=labels(base,'validation'); eligible=sorted(v for v in eligible_ids(w/'validation') if ref.get(v)==0)
    if len(eligible)<2: raise ValueError('Need at least 2 eligible negative debug vehicles; increase debug sample size')
    random.Random(42).shuffle(eligible); cut=max(1,len(eligible)//2)
    parts={'early':eligible[:cut]}; X,ids=last_windows(w/'validation',eligible[cut:],128)
    obj,hist=fit_detector(model,p,c,w,parts,seed,epochs)
    value,detail=synthetic_objective(scorer(model,obj,c['modeling']['device']),X,metadata=read(meta))
    dump(root/'technical'/model/f'{seed}.json',{'technical_only':True,'history':hist,'synthetic_auc':value,'synthetic':detail,'metadata':read(meta),'params':p,'selection_vehicles':ids,'early_vehicles':parts['early']})
