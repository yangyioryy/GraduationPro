"""CPU-only, fixed-optimizer comparison of raw and centered ClinicalBERT priors.

This is a small-data mechanism experiment, not a performance benchmark.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from dataloader.dataloader import DEFAULT_LABELS, PTBXLDataset, load_ptbxl_metadata
from models.factory import build_model, build_model_from_checkpoint
from options import DEFAULT_DATA_ROOT
from utils.clinical_prior import load_clinical_prior
from utils.paper_loss import PaperClassificationLoss, prediction_logits
from utils.metrics import compute_multilabel_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--prior-path', type=Path, default=ROOT/'runs/priors/ptbxl_clinicalbert.pt')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'runs/prior-center-20261208')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--samples', type=int, default=1250)
    parser.add_argument('--base-dim', type=int, default=8)
    parser.add_argument('--fusion-dim', type=int, default=16)
    parser.add_argument('--attention-heads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if min(args.steps,args.samples,args.threads) <= 0:
        parser.error('steps, samples and threads must be positive')
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prior = load_clinical_prior(args.prior_path, DEFAULT_LABELS)
    metadata = load_ptbxl_metadata(args.data_root)
    train = metadata.loc[metadata.strat_fold <= 8]
    valid = metadata.loc[metadata.strat_fold == 9]
    def select(frame):
        ids=[]
        for label in DEFAULT_LABELS:
            candidates=frame.loc[frame[label] == 1].copy()
            candidates['label_count']=candidates.target.map(np.sum)
            candidates=candidates.sort_values(['label_count','ecg_id'])
            candidates=candidates.loc[~candidates.ecg_id.isin(ids)]
            if not candidates.empty:
                ids.append(int(candidates.iloc[0].ecg_id))
        ids += [int(v) for v in frame.loc[~frame.ecg_id.isin(ids)].sort_values('ecg_id').ecg_id.head(8-len(ids))]
        if len(ids) != 8:
            raise ValueError('Need at least eight eligible records in each split')
        return ids
    train_ids, valid_ids = select(train), select(valid)
    def dataset(ids):
        ds=PTBXLDataset(metadata.set_index('ecg_id',drop=False).loc[ids],samples=args.samples,mode='valid')
        records=[ds[i] for i in range(len(ds))]
        return torch.stack([r[0] for r in records]),torch.stack([r[1] for r in records])
    x,y=dataset(train_ids); vx,vy=dataset(valid_ids)
    frequencies=np.stack(train.target).mean(0).tolist()
    criterion=PaperClassificationLoss(frequencies,tau=1,gamma_pos=0,gamma_neg=4,label_smoothing=.1)
    rates=y.mean(0).numpy()*.9+.05
    optima=[]
    for rate in rates:
        fun=lambda p: -(float(rate)*np.log(p)+(1-float(rate))*p**4*np.log1p(-p))
        optimum=minimize_scalar(fun,bounds=(1e-7,1-1e-7),method='bounded')
        optima.append(float(optimum.fun))
    results=dict(device='cpu',torch=torch.__version__,threads=args.threads,seed=args.seed,
        samples=args.samples,steps=args.steps,batch_size=8,train_ids=train_ids,valid_ids=valid_ids,
        targets=y.tolist(),optimizer=dict(name='adam',lr=.001,weight_decay=.1),
        loss_config=criterion.config(),constant_predictor_loss=sum(optima),
        raw_prior_sha256=hashlib.sha256(args.prior_path.read_bytes()).hexdigest(),runs={})
    def save():
        (args.output_dir/'comparison.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    def norm(t):return float(t.detach().double().norm())
    def evaluate(model):
        model.eval()
        with torch.no_grad():
            z=model(x);p=prediction_logits(z,criterion).sigmoid()
            vz=model(vx);vp=prediction_logits(vz,criterion).sigmoid()
            result=dict(loss=float(criterion(z,y)),probabilities=p.tolist(),
                probability_std=p.std(0,unbiased=False).tolist(),
                real_zero_max_logit_diff=float((z-model(torch.zeros_like(x))).abs().max()),
                validation_loss=float(criterion(vz,vy)),
                validation_metrics=compute_multilabel_metrics(vy.numpy(),vp.numpy()),
                stem_weight_norm=norm(model.stem.weight))
        model.zero_grad(set_to_none=True)
        inp=x[:1].clone().requires_grad_(True)
        criterion(model(inp),y[:1]).backward()
        result['input_gradient_norm']=norm(inp.grad)
        result['stem_gradient_norm']=norm(model.stem.weight.grad)
        model.zero_grad(set_to_none=True);model.train()
        return result
    first_parameters=None
    for mode in ('raw','centered'):
        torch.manual_seed(args.seed)
        config=dict(base_dim=args.base_dim,fusion_dim=args.fusion_dim,num_heads=args.attention_heads,
                    kv_stride=1,fusion_stride=1,dropout=0.,revision=2,prior_mode=mode)
        model=build_model('paper',labels=DEFAULT_LABELS,model_config=config,prior_payload=prior)
        params={n:p.detach().clone() for n,p in model.named_parameters()}
        if first_parameters is None:first_parameters=params
        else:
            if not all(torch.equal(first_parameters[n],p) for n,p in params.items()):
                raise AssertionError('The two modes must start with identical trainable parameters')
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.1)
        run=dict(config=config,history=[],initial=evaluate(model))
        results['runs'][mode]=run;save();started=time.time()
        for step in range(args.steps+1):
            optimizer.zero_grad(set_to_none=True)
            z=model(x);loss=criterion(z,y)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            if step%25==0 or step==args.steps:
                p=prediction_logits(z.detach(),criterion).sigmoid()
                row=dict(step=step,loss=float(loss.detach()),probability_std=p.std(0,unbiased=False).tolist(),
                         stem_weight_norm=norm(model.stem.weight),seconds=time.time()-started)
                run['history'].append(row);save()
                print(mode,step,'loss',round(row['loss'],6),'constant',round(sum(optima),6),
                      'seconds',round(row['seconds'],1),flush=True)
            if step < args.steps:loss.backward();optimizer.step()
        run['final']=evaluate(model)
        payload=dict(checkpoint_version=3,model_name='paper',model_config=model.model_config,
                     model=model.state_dict(),labels=list(DEFAULT_LABELS),prior_metadata=prior['metadata'],
                     loss_config=criterion.config(),optimizer_config=results['optimizer'],
                     config=dict(samples=args.samples,batch_size=8),epoch=0)
        path=args.output_dir/f'{mode}-diagnostic.pt';torch.save(payload,path)
        restored=build_model_from_checkpoint(torch.load(path,map_location='cpu',weights_only=False),labels=DEFAULT_LABELS).eval()
        model.eval()
        with torch.no_grad():
            if not torch.equal(model(x),restored(x)):raise AssertionError('Checkpoint changed outputs')
        run['checkpoint_roundtrip_exact']=True
        run['raw_prior_unchanged']=torch.equal(model.pgfa.prior_embeddings,prior['embeddings'])
        save();del model,optimizer,restored,payload;gc.collect()
    print('COMPLETE',args.output_dir/'comparison.json',flush=True)


if __name__=='__main__':
    main()
