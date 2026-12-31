"""Check descriptors, gradients, Adam and neutral final ownership on CPU."""
from queue import Queue
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from RL_Framework.tests.test_ready_transfer import Marker, Model, rt
from RL_Framework.tests.test_grouped_forward_anchor import learner, row
from RL_Framework.infra.elastic.native_nccl import send_gradients, receive_gradients


@pytest.mark.parametrize("neutral", [False, True])
def test_combined(monkeypatch, neutral):
    monkeypatch.setitem(sys.modules, "megatron.core.distributed", NS(finalize_model_grads=lambda m: None))
    def run(use_g, batch):
        torch.manual_seed(369)
        model=Model('cpu')
        e,_,_=learner(True)
        e.world_size=1
        e.provider=NS(num_moe_experts=None)
        e.model=[model]
        e.optimizer=None
        e.elastic_gradients_on_device=True
        e.skip_zero_advantage_backward=True
        e._native_metadata_batch=batch
        e._model_main_gradients=lambda:[p.main_grad for p in model.parameters()]
        e._zero_grad=lambda:None
        e._forward=lambda b: torch.nn.functional.logsigmoid(model(torch.nn.functional.one_hot(b['input_ids'][:,1:],8).float()).squeeze(-1))
        rows=[row(i%2) for i in range(8)]
        for r in rows[2:4]+(rows[-4:] if neutral else []):r['advantages'].zero_()
        wire=Queue()
        store=Marker()
        def spec(rank):return rt.transport.NcclReloadSpec('localhost',1234,2,rank,'cpu',session_id='test',rendezvous_store=store)
        frames=[]
        class Comm:
            def __init__(self,tx):self.group=self;self.tx=tx
            def broadcast_obj(self,item,src):
                if self.tx:
                    wire.put(item)
                    frames.append(len(item.get('tensors',[])) if 'tensors' in item else (0 if item.get('done') else 1))
                else:return wire.get(timeout=4)
            def broadcast(self,tensor,src):
                if self.tx:wire.put(tensor.clone())
                else:tensor.copy_(wire.get(timeout=4))
        e._native_receive_pair=(spec(1),Comm(True))
        rx=(spec(0),Comm(False))
        peer=NS(_native_send_pairs={'H':rx},_g_rx=None)
        if use_g:
            peer._g_rx=rt.ReadyTransfer(model,rx,step=7,source=7,epoch=3)
            rows[-1]['_last_native_grant']=True
        payload=e.compute_elastic_grouped_gradient_payload(iter([rows[:4],rows[4:]]),worker_id='H',target_core_id='dp0',step=7,state_version=7,membership_epoch=3,global_sample_count=96)
        if use_g:peer._g_rx.listen()
        send_gradients(e,payload.tensors)
        grads=list(receive_gradients(peer,'test'))
        assert getattr(e,'_g_tx',None) is peer._g_rx is None and wire.empty()
        def chunks(n):return [min(n-i,batch) for i in range(0,n,batch)]+[0]
        assert frames==(chunks(3)+chunks(5) if use_g else chunks(8)),frames
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        for p,g in zip(model.parameters(),grads,strict=True):p.grad=g.clone()
        opt.step()
        return [x.clone() for p in model.parameters() for x in (p,p.grad,*opt.state[p].values())]
    ref=run(False,32)
    for batch in (1,2,32,64):
        for a,b in zip(ref,run(True,batch),strict=True):torch.testing.assert_close(a,b,rtol=0,atol=0)
        print('M vs GM, neutral last group',neutral,'batch',batch,'exact')
