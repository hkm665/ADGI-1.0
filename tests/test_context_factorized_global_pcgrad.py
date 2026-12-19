import unittest
import torch
from scripts.context_factorized_global_pcgrad import project_global_pcgrad, run

class GlobalPCGradTests(unittest.TestCase):
    def test_projection_is_global_across_parameter_tensors(self):
        main=[torch.tensor([1.,0.]),torch.tensor([0.,1.])]
        aux=[torch.tensor([-2.,0.]),torch.tensor([3.,1.])]
        combined,conflict,cosine,coef=project_global_pcgrad(main,aux)
        self.assertTrue(conflict); self.assertLess(cosine,0.0)
        self.assertAlmostEqual(coef,-0.5,places=6)
        projected=[c-m for c,m in zip(combined,main)]
        dot_after=sum(torch.dot(m,a) for m,a in zip(main,projected))
        self.assertAlmostEqual(float(dot_after),0.0,places=6)
        self.assertAlmostEqual(float(sum(torch.dot(m,c) for m,c in zip(main,combined))),2.0,places=6)

    def test_aligned_gradient_is_not_projected(self):
        main=[torch.tensor([1.,0.]),torch.tensor([0.,1.])]
        aux=[torch.tensor([2.,0.]),torch.tensor([0.,3.])]
        combined,conflict,cosine,coef=project_global_pcgrad(main,aux)
        self.assertFalse(conflict); self.assertGreater(cosine,0.0); self.assertEqual(coef,0.0)
        self.assertTrue(torch.equal(combined[0],main[0]+aux[0]))
        self.assertTrue(torch.equal(combined[1],main[1]+aux[1]))

    def test_missing_gradient_blocks_are_supported(self):
        main=[torch.tensor([1.,0.]),None]
        aux=[torch.tensor([-2.,0.]),torch.tensor([0.,3.])]
        combined,conflict,_,_=project_global_pcgrad(main,aux)
        self.assertTrue(conflict); self.assertTrue(torch.equal(combined[0],main[0]))
        self.assertTrue(torch.equal(combined[1],aux[1]))

    def test_small_paired_protocol(self):
        result=run(steps=2,seeds=(1729,))
        row=result["per_seed"][0]
        self.assertTrue(row["initialization_identical"])
        self.assertTrue(row["optimizer_initial_states_identical"])
        self.assertTrue(row["training_schedules_identical"])
        self.assertIn("pcgrad_conflict_step_count",row["pcgrad"]["training"])
        self.assertEqual(result["schema_version"],2)

if __name__=="__main__": unittest.main()
