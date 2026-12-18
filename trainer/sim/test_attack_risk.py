"""R77 no-update model, feature, mask and checkpoint checks."""
from pathlib import Path
import tempfile
import unittest

import torch
import arena
import ppo_trainer as ppo


class AttackRiskTests(unittest.TestCase):
    def setUp(self):
        self.c = torch.zeros(1, 2, arena.ACTION_DIM)
        self.cat = torch.tensor([[arena.CATEGORY_INDEX[k] for k in ('attack_front','attack_side')]])
        self.mask = torch.ones_like(self.cat,dtype=torch.bool)
        d = arena.features.CARD_DIM
        self.c[:,:,2] = 3000 / 12000
        self.c[:,:,3] = 1 / 6
        self.c[:,:,d+8] = 2 / 4
        self.c[:,:,d+9] = 5000 / 16000

    def test_pair(self):
        f = arena.attack_risk_features
        v = f(self.c,self.cat,self.mask)
        torch.testing.assert_close(v,torch.tensor([[-.125,1.,0.,.5,1/6]]))
        torch.testing.assert_close(v,f(self.c.flip(1),self.cat.flip(1),self.mask))
        self.c[:,:,2] = 5000 / 12000
        self.assertEqual(f(self.c,self.cat,self.mask)[0,2].item(),1)
        self.c[:,:,2] = 1
        self.assertFalse(f(self.c,self.cat,self.mask)[0,:3].any())

    def test_no_leak(self):
        self.assertFalse(arena.attack_risk_features(self.c,self.cat*0,self.mask).any())
        self.mask[0,0] = False
        self.c[:,0] = torch.nan
        self.assertFalse(arena.attack_risk_features(self.c,self.cat,self.mask).any())

    def test_checkpoint(self):
        model = arena.ArenaNet(feature_schema_version=arena.FEATURE_SCHEMA_V2,
                               policy_arch_version=arena.POLICY_ARCH_HIERARCHICAL_V1,
                               independent_critic_encoder=True)
        base = ppo.build_ppo_checkpoint_payload(model,deck_signature='test')
        obj = arena.with_attack_risk(base)
        self.assertNotIn(arena.ATTACK_RISK_KEY,base['model'])
        with self.assertRaises(ValueError):
            arena.with_attack_risk(obj)
        variant = arena.build_model_from_checkpoint(obj)
        payload = ppo.build_ppo_checkpoint_payload(variant,deck_signature='test')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.pt'
            torch.save(payload,path)
            restored = arena.build_model_from_checkpoint(arena.load_checkpoint(path))
            a,c = ppo.partition_actor_critic_params(restored)
            self.assertEqual(sum(t.numel() for k,t in a if k==arena.ATTACK_RISK_KEY),5)
            self.assertNotIn(arena.ATTACK_RISK_KEY,dict(c))
            for bad in (dict(payload,attack_risk_version=0),dict(payload,attack_risk_version=True),
                        dict(base,attack_risk_version=1)):
                torch.save(bad,path)
                with self.assertRaises(ValueError):
                    arena.load_checkpoint(path)


if __name__=='__main__':
    unittest.main()
