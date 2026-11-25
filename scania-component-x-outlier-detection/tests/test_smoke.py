from pathlib import Path
import copy
import pytest
import yaml
from scania_outliers.modeling.optimization.protocol import technical_parameters, config_for

def test_single_smoke_profile():
    root=Path(__file__).resolve().parents[1]
    c=yaml.safe_load((root/'config/config.smoke.yaml').read_text())
    assert c['execution']['mode']=='debug' and c['execution']['development_only']
    assert c['execution']['max_vehicles_debug']==500
    p=technical_parameters(c)
    assert (p['window_size'],p['stride'],p['batch_size'])==(10,5,64)
    out=config_for(c,p)
    assert out['windowing']['window_size']==10 and out['windowing']['stride']==5
    assert 'winsorization' not in out['preprocessing']
    assert out['preprocessing']['scaling_method']=='scalar_robust'
    assert not list((root/'config').glob('config.debug_[0-9]*.yaml'))
    bad=copy.deepcopy(c); bad['smoke']['stride']=11
    with pytest.raises(ValueError): technical_parameters(bad)
