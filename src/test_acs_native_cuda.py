"""CPU tests for the optional ACS-BEV CUDA training profile."""
from unittest import TestCase
from unittest.mock import patch
import torch
from acs_native import Writer, N
from acs_native_stream import Write, EventInput
from acs_native_cuda import retain_allowed, RetainedACS, NativeACS


class TrainingMemory(TestCase):
    def test_budgets(self):
        self.assertTrue(retain_allowed(40, 46, 50, 28500))
        for burst in [(41, 46, 50, 30000), (40, 47, 50, 30000),
                      (40, 46, 51, 30000), (40, 46, 50, 28499)]:
            self.assertFalse(retain_allowed(*burst))

    def test_cpu_keeps_original_policy(self):
        model = RetainedACS(visual=False).train()
        with patch.object(NativeACS, 'forward', return_value=None), \
                patch.object(torch.cuda, 'mem_get_info', side_effect=AssertionError):
            for checkpoint in [True, False]:
                model.writer.checkpoint_writes = checkpoint
                model(None)
                self.assertEqual(model.writer.checkpoint_writes, checkpoint)

    def test_two_consecutive_writes_preserve_outputs_and_gradients(self):
        torch.manual_seed(511)
        torch.set_num_threads(3)
        model = Writer().train()
        images = [torch.randn(32, 56, 96) for _ in range(2)]
        def exercise(recompute):
            model.zero_grad(set_to_none=True)
            model.checkpoint_writes = recompute
            state = None
            frames = [v.clone().requires_grad_() for v in images]
            for i, frame in enumerate(frames):
                time = 100000*i
                pose = (.25*i, 0., .01*i)
                ev = EventInput(0, i, time, pose, False)
                step = Write(time+36000, i+1, time+39000, pose, (ev,))
                state = model.publish(state, step, {(i, 0): (frame, None)})
            state.value.square().sum().div(N).backward()
            grads = {k: p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
            for i, frame in enumerate(frames):
                self.assertGreater(float(frame.grad.norm()), 0)
                grads[f'input-{i}'] = frame.grad
            return state.value.detach(), state.stamp, grads
        old, new = exercise(True), exercise(False)
        torch.testing.assert_close(old[0], new[0], atol=0, rtol=0)
        torch.testing.assert_close(old[1], new[1], atol=0, rtol=0)
        torch.testing.assert_close(old[2], new[2], atol=2.e-6, rtol=2.e-5)
