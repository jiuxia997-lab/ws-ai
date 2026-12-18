"""Reuse R80 public transfer test verbatim with unchanged visible features."""
from replay import *
import public80

if __name__=='__main__':
    assert __debug__ and sha(old/'public_plan.json')=='4c10caef7a590cc1e425e3f543e31b27da67aa3ad6536f5d844cdf1bac2adefc'
    assert read(x/'corrected/plan.json')['jobs']==base['jobs']
    features=read(old/'public_plan.json')['features']
    # Keep the exact R80 classifier, null permutations and validation split.
    code=inspect.getsource(public80.test)
    tail=code[code.index('    F=np.array'):]
    ns=dict(vars(public80),x=x)
    exec('def evaluate(features,jobs):\n'+tail,ns)
    ns['evaluate'](features,base['jobs'])
