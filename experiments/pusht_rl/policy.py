"""Conditional flow matching on 8-action chunks. PPO adapts the distribution at t=0."""
import math
import torch
from torch import nn
from features import DIM,G,K,SCALE

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.LayerNorm(384), nn.Linear(384,512),nn.SiLU(),nn.Linear(512,384))
    def forward(self,x):
        return x+self.body(x)

class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(DIM-G,96),nn.SiLU(),nn.Linear(96,48),nn.LayerNorm(48))
        self.net=nn.Sequential(nn.Linear(G+48+2*K+17,384),Residual(),Residual(),Residual(),nn.LayerNorm(384),nn.Linear(384,2*K))
        self.register_buffer('freq',torch.arange(1,9)*math.pi)
        self.register_buffer('scale',SCALE[None,:,None])

    def context(self,x):
        return torch.cat([x[:,:G],self.hidden(x[:,G:])*.25],-1)

    def velocity(self,c,a,t):
        f=t*self.freq
        return self.net(torch.cat([c,a,t,torch.cos(f),torch.sin(f)],-1))

    def loss(self,x,y):
        t=torch.rand(len(y),1,device=y.device)
        a=torch.randn_like(y)
        g=x[:,:G]+torch.randn_like(x[:,:G])*.013
        noisy=torch.cat([g,x[:,G:]],-1)
        return (self.velocity(self.context(noisy),torch.lerp(a,y,t),t)-(y-a)).square().mean()

    def sample(self,x,noise,pos):
        ctx=self.context(x)
        a=noise
        for j in range(10):
            a=a+.1*self.velocity(ctx,a,a.new_full((len(a),1),j*.1))
        return (pos[:,None]+a.view(len(a),K,2)*self.scale).clamp(0,512)

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        def body(n):
            return nn.Sequential(nn.Linear(DIM,192),nn.Tanh(),nn.Linear(192,128),nn.Tanh(),nn.Linear(128,n))
        self.actor=body(K*2+1)
        self.critic=body(1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,x):
        z=torch.cat([x[:,:G],.12*x[:,G:]],-1)
        v=self.critic(z).squeeze(-1)
        out=self.actor(z)
        mu=1.5*torch.tanh(out[:,:-1]/1.5)
        sd=torch.exp(.65*torch.tanh(out[:,-1:]))
        return torch.distributions.Normal(mu,sd),v
