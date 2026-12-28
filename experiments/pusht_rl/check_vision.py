"""Compare pose estimates on demos and independent synthetic starts before and after encoding."""
import subprocess
import gym_pusht
import gymnasium as gym
import numpy as np
from vision import pose,D

def main():
    demos=np.memmap('data/rgb.bin',np.uint8,mode='r',shape=(25650,96,96,3))
    within=np.diff(np.load('data/train.npz')['ep'])==0
    b=np.stack([pose(im) for im in demos])
    da=np.degrees(np.arccos(np.clip((b[1:,2:]*b[:-1,2:]).sum(1),-1,1)))[within]
    print('Demos',len(da),'pairs, jumps over 45 degrees',int((da>45).sum()))
    # State is a diagnostic label only. The policy does not receive it.
    env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos')
    frames=[]
    truth=[]
    for seed in range(520000,520250):
        obs,info=env.reset(seed=seed)
        x,y,a=info['block_pose']
        truth.append([x-D*np.sin(a),y+D*np.cos(a),np.cos(a),np.sin(a)])
        frames.append(obs['pixels'])
    env.close()
    t=np.array(truth)
    args=['ffmpeg','-loglevel','error','-threads','1']
    av1=subprocess.check_output(args+['-f','rawvideo','-s','96x96','-pix_fmt','rgb24','-r','10','-i','pipe:0',
                                '-an','-threads','2','-c:v','libaom-av1','-cpu-used','8','-crf','30',
                                '-pix_fmt','yuv420p','-f','ivf','pipe:1'],input=np.stack(frames).tobytes())
    raw=subprocess.check_output(args+['-i','pipe:0','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],input=av1)
    for label,images in [('RGB',frames),('AV1 proxy',np.frombuffer(raw,dtype=np.uint8).reshape(-1,96,96,3))]:
        pred=np.stack([pose(im) for im in images])
        err=np.linalg.norm(pred[:,:2]-t[:,:2],axis=1)
        angle=np.degrees(np.arccos(np.clip((pred[:,2:]*t[:,2:]).sum(1),-1,1)))
        print(label,'median/p90 XY',np.percentile(err,[50,90]),'degrees',np.percentile(angle,[50,90]))

if __name__=='__main__':
    main()
