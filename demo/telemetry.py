"""Read-only inference telemetry: real embeddings and actual denoiser inputs."""
import numpy as np


class EmbeddingProjection:
    def __init__(self, bank, count=180):
        rng=np.random.default_rng(42)
        self.indices=np.sort(rng.choice(len(bank['captions']),min(count,len(bank['captions'])),replace=False))
        vectors=np.array(bank['embeddings'][self.indices],dtype=np.float32)
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
        self.mean=vectors.mean(0)
        _,singular,vh=np.linalg.svd(vectors-self.mean,full_matrices=False)
        self.basis=vh[:3].T
        self.variance=float((singular[:3]**2).sum()/(singular**2).sum())
        self.background=(vectors-self.mean)@self.basis
        self.scale=float(np.linalg.norm(self.background,axis=1).max()) or 1.

    def project(self,bank,query,retrieved):
        vectors=np.array(bank['embeddings'][retrieved],dtype=np.float32)
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
        query=np.array(query,dtype=np.float32);query/=max(float(np.linalg.norm(query)),1e-8)
        query_xyz=(query-self.mean)@self.basis
        coords=(vectors-self.mean)@self.basis
        scale=max(self.scale,float(np.linalg.norm(query_xyz)),float(np.linalg.norm(coords,axis=1).max()))
        return {'background':(self.background/scale).round(5).tolist(),
                'query':(query_xyz/scale).round(5).tolist(),
                'neighbors':[{'xyz':(coord/scale).round(5).tolist(),'rank':rank+1,
                              'caption':bank['captions'][int(index)],'cosine':float(query@vector)}
                             for rank,(index,coord,vector) in enumerate(zip(retrieved,coords,vectors))],
                'method':'PCA fitted to 180 fixed training-caption embeddings; query and retrieved captions projected into that basis',
                'explained_variance':self.variance,
                'note':'A 3D projection loses information; retrieval uses cosine similarity in the full 512-dimensional space.'}


def traced_generate(model,vocab,visual,semantic,emit=None):
    """Observe the unchanged generate method; restore the hook even on failure."""
    frames=[]
    original=model.denoise
    had_override='denoise' in model.__dict__
    prior_override=model.__dict__.get('denoise')
    def record(ids,timestep=None):
        values=ids[0].detach().cpu().tolist()
        if 2 in values:values=values[:values.index(2)]
        frame={'index':len(frames),'tokens':[vocab.tokens[i] for i in values],
               'mask':[i==model.cfg.mask_id for i in values],
               'resolved':sum(i!=model.cfg.mask_id for i in values),'total':len(values),
               'timestep':int(timestep[0].item()) if timestep is not None else 0}
        frames.append(frame)
        if emit:emit({'type':'denoising','frame':frame})
    def observed(ids,timestep,memory):
        record(ids,timestep)
        return original(ids,timestep,memory)
    model.denoise=observed
    try:
        tokens=model.generate(visual,semantic,steps=12,guidance=1.,seed=42)
        record(tokens)
    finally:
        if had_override:model.denoise=prior_override
        else:del model.denoise
    return tokens,frames
