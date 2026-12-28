"""PushT predictors. T uses Lucas Maes' upstream ARPredictor (see LEWM-LICENSE).
RWKV uses the repository's official x070 parameters with explicit differentiable state.
"""
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from rwkv_lewm.rwkv_v7_cuda_dynamics import load_official_rwkv_v7
from rwkv_lewm.modules import modulate
from lewm_module import ARPredictor

D=192
DEPTH=6

def map_state(state,fn):
    if state is None:return None
    return tuple(tuple(fn(x) for x in layer) for layer in state)

def reset_rows(state,mask):
    # True marks beginning of an episode, not an update of an existing slot.
    return map_state(state,lambda x:x.masked_fill(mask.reshape(-1,*([1]*(x.ndim-1))),0))

def branch(state,n):
    return map_state(state,lambda x:x.repeat_interleave(n,dim=0))

def scan(r,w,k,v,neg,write,s=None):
    """Same row-major value-by-key layout as rwkv7_clampw.cu. No in-place updates."""
    B,T,C=r.shape
    with torch.autocast('cuda',enabled=False):
        r,w,k,v,neg,write=[q.float().reshape(B,T,C//64,64) for q in (r,w,k,v,neg,write)]
        decay=(-0.6065306597*w.sigmoid()).exp()
        if s is None: s=r.new_zeros((B,C//64,64,64))
        assert s.dtype==torch.float32 and s.shape==(B,C//64,64,64)
        ys=[]
        for j in range(T):
            a=s @ neg[:,j,...,None]
            s=torch.addcmul(s*decay[:,j,:,None,:],a,write[:,j,:,None,:])
            s=torch.addcmul(s,v[:,j,...,None],k[:,j,:,None,:])
            ys.append((s @ r[:,j,...,None]).flatten(1))
        return torch.stack(ys,1),s

def shift(x,last):
    if last is None:last=torch.zeros_like(x[:,:1])
    return torch.cat((last,x[:,:-1]),1)-x

class X070(nn.Module):
    def __init__(self,i,template):
        super().__init__()
        args=SimpleNamespace(n_embd=D,dim_att=D,dim_ffn=3584,n_layer=DEPTH,head_size=64,my_testing='x070')
        official=load_official_rwkv_v7()
        self.att=official.RWKV_Tmix_x070(args,i)
        self.ffn=official.RWKV_CMix_x070(args,i)
        # AdaLN already starts with closed gates. Avoid a second zero on both branches.
        self.att.output.reset_parameters()
        self.ffn.value.reset_parameters()
        self.norm1=template.norm1
        self.norm2=template.norm2
        self.mod=template.adaLN_modulation
        self.ln1=nn.LayerNorm(D)
        self.ln2=nn.LayerNorm(D)
        self.dropout=nn.Dropout(.1)

    def forward(self,x,c,first,state):
        s,last,prev=(None,None,None) if state is None else state
        sx,cx,gx,sy,cy,gy=self.mod(c).chunk(6,-1)
        h=self.ln1(modulate(self.norm1(x),sx,cx))
        d=shift(h,last)
        m=self.att
        xr,xw,xk,xv,xa,xg=[h+d*u for u in (m.x_r,m.x_w,m.x_k,m.x_v,m.x_a,m.x_g)]
        r=m.receptance(xr)
        w=m.w0+torch.tanh(xw @ m.w1) @ m.w2
        k=m.key(xk)
        v=m.value(xv)
        if first is None:first=v
        else:v=v+(first-v)*torch.sigmoid(m.v0+(xv @ m.v1) @ m.v2)
        a=torch.sigmoid(m.a0+(xa @ m.a1) @ m.a2)
        g=torch.sigmoid(xg @ m.g1) @ m.g2
        kk=F.normalize((k*m.k_k).unflatten(-1,(-1,64)),dim=-1).flatten(-2)
        k=k*(1+(a-1)*m.k_a)
        args=[u.to(torch.bfloat16) for u in (r,w,k,v,-kk,kk*a)]
        y,s=scan(*args,s)
        y=m.ln_x(y.flatten(0,1)).reshape_as(h)
        rk=(r*k).unflatten(-1,(-1,64))*m.r_k
        y=y+(rk.sum(-1,keepdim=True)*v.unflatten(-1,(-1,64))).flatten(-2)
        x=x+gx*self.dropout(m.output(y*g))
        u=self.ln2(modulate(self.norm2(x),sy,cy))
        mixed=u+shift(u,prev)*self.ffn.x_k
        x=x+gy*self.dropout(self.ffn.value(self.dropout(F.relu(self.ffn.key(mixed)).square())))
        return x,first,(s,h[:,-1:].clone(),u[:,-1:].clone())

class Dynamics(nn.Module):
    def __init__(self,rwkv):
        super().__init__()
        self.rwkv=rwkv
        self.cfg=SimpleNamespace(input_dim=D)
        predictor=ARPredictor(num_frames=3,depth=6,heads=16,mlp_dim=2048,input_dim=D,hidden_dim=D,
                              output_dim=D,dim_head=64,dropout=.1,emb_dropout=0.)
        if rwkv:
            self.layers=nn.ModuleList([X070(i,b) for i,b in enumerate(predictor.transformer.layers)])
            self.norm=predictor.transformer.norm
        else:
            self.predictor=predictor

    def forward(self,x,state=None,cond=None):
        assert cond is not None and cond.shape==x.shape
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if not self.rwkv:
                assert state is None and x.size(1)<=3
                return self.predictor(x,cond).float(),None
            if state is not None:assert len(state)==len(self.layers)
            first=None
            updated=[]
            for i,m in enumerate(self.layers):
                x,first,new=m(x,cond,first,None if state is None else state[i])
                updated.append(new)
            return self.norm(x).float(),tuple(updated)

    def step(self,x_t,state,cond_t):
        y,state=self(x_t[:,None],state,cond_t[:,None])
        return y[:,0],state
