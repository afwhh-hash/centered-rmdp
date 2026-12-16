"""Small numerical contracts and integrity checks for the released data."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import reproduce
reproduce.environment()

import numpy as np
from experiments.common import CONFIG, RESULTS, read, rows
from centered.suffix import _exclude_q_target
from recentering.models import make_model
from rmdp.kl import solve_kl_rows
from rmdp.core import bellman, value_iteration
from sampled.algorithms import PairedSampler
from sampled.sampled_s30.run import ranking
from value_spread.mixed import prepare_base, shifted_instance
from value_spread.rvi import audit_endpoint, refine_rvi, warm_rvi


class NumericalTests(unittest.TestCase):
    def test_kl_support_and_translation(self):
        p = np.array([[.25,.75,0.],[.6,0.,.4]])
        v = np.array([-.5,.2,1.3])
        result = solve_kl_rows(p,v,.05)
        np.testing.assert_allclose(result.kl,.05,atol=1e-10)
        np.testing.assert_allclose(result.probabilities.sum(1),1)
        self.assertTrue(np.all(result.probabilities[p==0]==0))
        np.testing.assert_allclose(solve_kl_rows(p,v+3,.05).value,result.value+3)
        np.testing.assert_allclose(solve_kl_rows(p,v,0.).value,p@v)
        np.testing.assert_allclose(solve_kl_rows(p,v,10.).value,[-.5,-.5])

    def test_all_environments(self):
        models=read(CONFIG/'recentering.json')['cells']
        self.assertEqual(len(models),27)
        self.assertEqual(sum(len(x['evaluation_seeds']) for x in models),63)
        for cell in models:
            mdp=make_model(cell,cell['evaluation_seeds'][0])
            self.assertEqual(mdp.reward.shape,(cell['states'],cell['actions']))
            np.testing.assert_allclose(mdp.transition.sum(2),1.)
            if cell['family']=='garnet':
                self.assertTrue(set(cell['evaluation_seeds']).isdisjoint(cell['development_seeds']))

    def test_spread_policy_invariance_and_rvi(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            (folder/'base').mkdir()
            prepare_base(folder,7310)
            with np.load(folder/'base/seed-7310.npz') as data:
                m,v,q=shifted_instance(data,24)
                ref=value_iteration(m)
                np.testing.assert_allclose(ref['policy'],data['policy'],atol=1e-9)
                np.testing.assert_allclose(ref['q'],q,atol=1e-9)
                _,start,_,_=warm_rvi(m,.1*m.alpha,500)
                final,n,b,_=refine_rvi(m,start,.001,500)
                self.assertGreater(n,0)
                audit_endpoint(m,final,b,q,ref['certificate'],.001)
                _,new=bellman(m,v)
                self.assertFalse(_exclude_q_target(q,q,new-q,m.gamma,.0001))

    def test_paired_samples(self):
        p=np.array([[[.4,.6]],[[.25,.75]]])
        a,b=PairedSampler(p,42),PairedSampler(p,42)
        np.testing.assert_array_equal(a.draw_counts(512)+a.draw_counts(512),b.draw_counts(1024))
        self.assertEqual(a.prefix_hash(),b.prefix_hash())

    def test_no_evaluation_tuning(self):
        with self.assertRaises(ValueError):
            ranking([{'task':{'split':'evaluation'}}],'drq',[0],1)
        for b in (3,6,15):
            cfg=read(CONFIG/f'sampled_b{b}.json')
            self.assertEqual(len(cfg['development_model_seeds']),3)
            self.assertTrue(set(cfg['evaluation_model_seeds']).isdisjoint(cfg['development_model_seeds']))
            streams=[set(cfg[k+'_sampling_seeds']) for k in ('screen','confirmation','evaluation')]
            self.assertEqual(sum(map(len,streams)),len(set.union(*streams)))


class DataTests(unittest.TestCase):
    def test_spread_snapshots(self):
        cases=rows(RESULTS/'value_spread.csv')
        self.assertEqual(len(cases),180)
        self.assertEqual(sum(r['phase_one_hit']=='True' for r in cases),179)
        with ZipFile(RESULTS/'spread_handoffs.zip') as archive:
            for row in cases:
                name=f"d{int(row['d_over_alpha']):02d}-s{row['seed']}"
                meta=json.loads(archive.read(name+'.json'))
                self.assertLessEqual(meta['certificate'],.125*.5)
                self.assertEqual(meta['calls'],int(row['phase_one_calls']))
                with np.load(io.BytesIO(archive.read(name+'.npz')),allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['center'],meta['center'])
                    self.assertTrue((data['point_q']>0).all())
                for m in ['row_local','oe','mp']:
                    self.assertLessEqual(float(row[m+'_q_bound']),.001)

    def test_maintenance(self):
        h=hashlib.sha256((RESULTS/'refinement_start.npz').read_bytes()).hexdigest()
        self.assertEqual(h,read(RESULTS/'start_audit.json')['snapshot_sha256'])
        ref=read(RESULTS/'reference.json')
        costs=np.array(ref['reference_policy']) @ np.array(ref['costs'])
        self.assertTrue(np.all(costs<=4+1e-9))
        self.assertEqual(np.isclose(costs,4).sum(),17)
        data=rows(RESULTS/'maintenance.csv')
        self.assertEqual(len(data),216)
        for row in data:
            self.assertEqual(int(row['budget']),int(row['consumed']))
            if row['method']=='Mirror-Prox':
                self.assertEqual(int(row['budget']),2048*int(row['updates']))

    def test_timing_coverage(self):
        data=rows(RESULTS/'timing.csv')
        self.assertEqual(len(data),1530)
        self.assertEqual(len({(r['S'],r['tau'],r['target'],r['seed'],r['method']) for r in data}),1530)
        for m,count in [('OE',506),('MP',508),('Clarabel',510)]:
            self.assertEqual(sum(int(r['ok']) for r in data if r['method']==m),count)

    def test_reference_summaries(self):
        from figures.report import render
        with tempfile.TemporaryDirectory() as name:
            out=Path(name)
            render(out)
            summary=rows(out/'warm_start_summary.csv')
            self.assertEqual(len(summary),6)
            for x in summary:
                if x['level']=='target_seeking':
                    self.assertEqual(int(x['q_hits']),61)
                    self.assertAlmostEqual(float(x['success_equal_family']),.9527777777777777)
            counts=(out/'value_spread_counts.tex').read_text()
            self.assertIn('fixed midpoint & 30 & 29 & 0 & 0 & 0 & 0', counts)
            self.assertIn('local offset & 30 & 30 & 30 & 30 & 30 & 30', counts)
            pooled=rows(out/'value_spread_summary.csv')[-1]
            self.assertEqual([float(pooled[k]) for k in ('rvi_from_oe','oe_calls','mp_calls')],[33,241,396])
            self.assertEqual(len(rows(out/'sampled_curves.csv')),90)
            self.assertEqual(len(rows(out/'Garnet_summary.csv')),51)
            for stem in ('refinement_gains','sampled_connectivity','warm_start_average',
                         'warm_start_mp_policy','sampled_key','structured_garnet',
                         'constrained_maintenance','Garnet_refinement'):
                self.assertTrue((out/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF'))


if __name__=='__main__':
    unittest.main()
