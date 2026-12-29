"""Causal and gradient checks, including the two task action interfaces."""
import torch
import prefix_jepa as direct
from rwkv_lewm.modules import LeWMActionEncoder

def causal(model, width, device):
    assert not hasattr(model,'intent_actor') and not hasattr(model,'context')
    z=torch.randn(4,192,device=device,requires_grad=True)
    h=torch.randn_like(z,requires_grad=True)
    a=torch.randn(4,64,width,device=device,requires_grad=True)
    v=direct.query(model,z,h,a)
    assert v.shape==(4,64,192)
    for t in (1,5,16,32,63):
        changed=a.detach().clone()
        changed[:,t:]=torch.randn_like(changed[:,t:])*20
        other=direct.query(model,z,h,changed)
        torch.testing.assert_close(other[:,:t],v[:,:t],atol=0,rtol=0)
        assert (other[:,t:]-v[:,t:]).abs().max()>1e-5
        exact=direct.query(model,z,h,a[:,:t],True)
        torch.testing.assert_close(exact[:,0],v[:,t-1],atol=1e-5,rtol=1e-4)
        g=torch.autograd.grad(v[:,t-1].square().mean(),(z,h,a),retain_graph=True)
        assert min(x.norm() for x in g)>0 and not g[2][:,t:].count_nonzero()
        assert g[2][:,0].norm()>0
        # Constant suffix leaves gradients through anchor, memory, actions and weights intact.
        weights=tuple(model.prefix.parameters())
        g0=torch.autograd.grad(v[:,:t].sum(),(z,h,*weights),retain_graph=True)
        g1=torch.autograd.grad(other[:,:t].sum(),(z,h,*weights))
        for x,y in zip(g0,g1,strict=True):torch.testing.assert_close(x,y,atol=0,rtol=0)
    print('PASS causal suffix, terminal, history and gradient checks',width,device,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(27)
    for width in (10,18):
        model=torch.nn.Module()
        model.action_encoder=LeWMActionEncoder(width,192)
        model.prefix=direct.PrefixHead()
        causal(model,width,'cpu')
