import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup
from training_state import load_progress,save_progress


class TrainingStateTest(unittest.TestCase):
    @staticmethod
    def setup_training(device="cpu"):
        torch.manual_seed(42)
        np.random.seed(42)
        model = nn.Sequential(nn.Linear(3,5),nn.Dropout(.3),nn.Linear(5,1)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.01)
        scheduler = get_linear_schedule_with_warmup(optimizer,num_warmup_steps=3,num_training_steps=18)
        packs = [np.array([i,i+1]) for i in range(0,12,2)]
        return model,optimizer,scheduler,packs

    @staticmethod
    def epoch(model,optimizer,scheduler,packs):
        np.random.shuffle(packs)
        device = next(model.parameters()).device
        x = torch.arange(36,dtype=torch.float,device=device).reshape(12,3)/36
        y = torch.arange(12,dtype=torch.float,device=device)[:,None]/12
        for indices in packs:
            optimizer.zero_grad()
            loss = (model(x[indices])-y[indices]).square().mean()
            loss.backward()
            optimizer.step()
            scheduler.step()

    def test_epoch_resume_matches_uninterrupted_training_exactly(self):
        self.check_resume("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda_resume_preserves_optimizer_and_dropout_state(self):
        self.check_resume("cuda")

    def check_resume(self,device):
        model,opt,sched,packs = self.setup_training(device)
        for _ in range(3):
            self.epoch(model,opt,sched,packs)
        expected = {k:v.clone() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            model,opt,sched,packs = self.setup_training(device)
            self.epoch(model,opt,sched,packs)
            path = Path(folder)/"progress.pt"
            save_progress(path,model,opt,sched,1,packs,[],{"seed":42},device)
            torch.rand(100)
            np.random.rand(100)
            model,opt,sched,_ = self.setup_training(device)
            completed,packs,_ = load_progress(path,model,opt,sched,{"seed":42},device)
            self.assertEqual(completed,1)
            for _ in range(completed,3):
                self.epoch(model,opt,sched,packs)
            for key,value in model.state_dict().items():
                self.assertTrue(torch.equal(value,expected[key]),key)
            with self.assertRaises(ValueError):
                load_progress(path,model,opt,sched,{"seed":7},device)


if __name__=="__main__":
    unittest.main()
