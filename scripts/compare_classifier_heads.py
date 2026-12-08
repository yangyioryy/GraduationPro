"""Compare isolated classifier heads on a shared, trainable ECG backbone on CPU.

Diagnostic model artifacts are not production checkpoints. Optimizer settings
are deliberately fixed to Adam/lr=.001/weight_decay=.1 for this experiment.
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
from models.factory import build_model
from models.diagnostic_heads import ECGPooledHead, AuthorDecoderHead
from options import DEFAULT_DATA_ROOT
from utils.clinical_prior import load_clinical_prior
from utils.paper_loss import PaperClassificationLoss, prediction_logits
from utils.metrics import compute_multilabel_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'runs/head-comparison-20261208')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--prior-path', type=Path, default=ROOT/'runs/priors/ptbxl_clinicalbert.pt')
    parser.add_argument('--heads', nargs='+', choices=['current','pooled','author'], default=['current','pooled','author'])
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--train-records', type=int, default=8)
    parser.add_argument('--valid-records', type=int, default=8)
    parser.add_argument('--samples', type=int, default=1250)
    parser.add_argument('--base-dim', type=int, default=8)
    parser.add_argument('--fusion-dim', type=int, default=16)
    parser.add_argument('--attention-heads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--threads', type=int, default=2)
    args=parser.parse_args()
    if min(args.steps,args.samples,args.threads)>0 and min(args.train_records,args.valid_records)>=8:
        pass
    else:parser.error('Positive steps/samples/threads and at least 8 records per split are required')
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    prior=load_clinical_prior(args.prior_path,DEFAULT_LABELS)
    metadata=load_ptbxl_metadata(args.data_root)
    train=metadata.loc[metadata.strat_fold<=8]
    valid=metadata.loc[metadata.strat_fold==9]
    def select(frame,count):
        ids=[]
        per_class=max(count//len(DEFAULT_LABELS),1)
        for label in DEFAULT_LABELS:
            rows=frame.loc[frame[label]==1].copy()
            rows['label_count']=rows.target.map(np.sum)
            rows=rows.sort_values(['label_count','ecg_id'])
            ids += [int(v) for v in rows.loc[~rows.ecg_id.isin(ids)].ecg_id.head(per_class)]
        ids += [int(v) for v in frame.loc[~frame.ecg_id.isin(ids)].sort_values('ecg_id').ecg_id.head(count-len(ids))]
        if len(ids)!=count:raise ValueError('Insufficient eligible records')
        return ids
    train_ids,valid_ids=select(train,args.train_records),select(valid,args.valid_records)
    def tensors(ids):
        ds=PTBXLDataset(metadata.set_index('ecg_id',drop=False).loc[ids],samples=args.samples,mode='valid')
        rows=[ds[i] for i in range(len(ds))]
        return torch.stack([r[0] for r in rows]),torch.stack([r[1] for r in rows])
    x,y=tensors(train_ids);vx,vy=tensors(valid_ids)
    frequencies=np.stack(train.target).mean(0).tolist()
    criterion=PaperClassificationLoss(frequencies,tau=1,gamma_pos=0,gamma_neg=4,label_smoothing=.1)
    rates=y.mean(0).numpy()*.9+.05
    constant=sum(float(minimize_scalar(lambda p: -(float(q)*np.log(p)+(1-float(q))*p**4*np.log1p(-p)),
                                      bounds=(1e-7,1-1e-7),method='bounded').fun) for q in rates)
    # Identical precomputed training batches; do not let head dropout alter data order.
    generator=torch.Generator().manual_seed(args.seed)
    batches=[]
    while len(batches)<args.steps:
        order=torch.arange(len(x)) if len(x)==8 else torch.randperm(len(x),generator=generator)
        batches.extend(order[i:i+8] for i in range(0,len(order),8))
    batches=batches[:args.steps]
    model_config=dict(base_dim=args.base_dim,fusion_dim=args.fusion_dim,num_heads=args.attention_heads,
                      kv_stride=1,fusion_stride=1,dropout=0.,revision=2,prior_mode='raw')
    torch.manual_seed(args.seed)
    reference=build_model('paper',labels=DEFAULT_LABELS,model_config=model_config,prior_payload=prior)
    common={k:v.clone() for k,v in reference.state_dict().items() if not k.startswith('pgfa.')}
    del reference
    def construct(name):
        torch.manual_seed(args.seed)
        model=build_model('paper',labels=DEFAULT_LABELS,model_config=model_config,prior_payload=prior)
        if name=='pooled':model.pgfa=ECGPooledHead(len(DEFAULT_LABELS),args.fusion_dim)
        elif name=='author':model.pgfa=AuthorDecoderHead(len(DEFAULT_LABELS),args.fusion_dim,
                    prior_embeddings=prior['embeddings'],num_heads=args.attention_heads,num_layers=2)
        state=model.state_dict()
        for k,v in common.items():state[k]=v
        model.load_state_dict(state,strict=True)
        assert all(torch.equal(model.state_dict()[k],v) for k,v in common.items())
        return model
    results=dict(device='cpu',torch=torch.__version__,threads=args.threads,seed=args.seed,
        model_config=model_config,steps=args.steps,batch_size=8,train_ids=train_ids,valid_ids=valid_ids,
        optimizer=dict(name='adam',lr=.001,weight_decay=.1),loss_config=criterion.config(),
        constant_predictor_loss=constant,batch_schedule_sha256=hashlib.sha256(b''.join(i.numpy().tobytes() for i in batches)).hexdigest(),
        prior_sha256=hashlib.sha256(args.prior_path.read_bytes()).hexdigest(),runs={})
    author_source=ROOT/'models/MSS-Net/MSS_Net.py'
    if author_source.exists():results['author_source_sha256']=hashlib.sha256(author_source.read_bytes()).hexdigest()
    def save(): (args.output_dir/'comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    def norm(t):return float(t.detach().double().norm())
    @torch.no_grad()
    def predictions(model,inputs):
        return torch.cat([model(inputs[i:i+8]) for i in range(0,len(inputs),8)])
    def measure(model,full=False):
        model.eval()
        with torch.no_grad():
            logits=predictions(model,x);p=prediction_logits(logits,criterion).sigmoid()
            result=dict(loss=float(criterion(logits,y)),probability_std=p.std(0,unbiased=False).tolist(),
                exact_match=float(((p>=.5)==y.bool()).all(1).float().mean()),stem_weight_norm=norm(model.stem.weight))
            if full:
                val=predictions(model,vx)
                features=model.forward_features(x[:2])
                result.update(probabilities=p.tolist(),validation_loss=float(criterion(val,vy)),
                    validation_metrics=compute_multilabel_metrics(vy.numpy(),prediction_logits(val,criterion).sigmoid().numpy()),
                    real_zero_max_logit_diff=float((logits-predictions(model,torch.zeros_like(x))).abs().max()),
                    feature_comparison={key:dict(std=float(features[key].std()),
                        between_record_max_diff=float((features[key][0]-features[key][1]).abs().max()))
                        for key in ('F1','F2','Vout')})
        if full:
            model.zero_grad(set_to_none=True)
            sample=x[:1].clone().requires_grad_(True)
            criterion(model(sample),y[:1]).backward()
            result.update(input_gradient_norm=norm(sample.grad),stem_gradient_norm=norm(model.stem.weight.grad))
            model.zero_grad(set_to_none=True)
        model.train()
        return result
    for name in args.heads:
        model=construct(name)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.1)
        run=dict(head=name,parameter_count=sum(p.numel() for p in model.parameters()),
                 shared_backbone_exact=True,initial=measure(model,True),history=[])
        results['runs'][name]=run;save();started=time.time()
        for step in range(args.steps+1):
            if step%25==0 or step==args.steps:
                snapshot=measure(model);snapshot.update(step=step,seconds=time.time()-started)
                run['history'].append(snapshot);save()
                print(name,step,'eval_train_loss',round(snapshot['loss'],6),'constant',round(constant,6),
                      'match',round(snapshot['exact_match'],3),'seconds',round(snapshot['seconds'],1),flush=True)
            if step==args.steps:break
            optimizer.zero_grad(set_to_none=True);ids=batches[step]
            loss=criterion(model(x[ids]),y[ids])
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward();optimizer.step()
        run['final']=measure(model,True)
        model.eval()
        artifact=dict(artifact_type='classifier_head_diagnostic',head=name,model_config=model_config,
                      model=model.state_dict(),prior_embeddings=prior['embeddings'],labels=list(DEFAULT_LABELS),
                      optimizer_config=results['optimizer'],loss_config=criterion.config(),samples=args.samples)
        path=args.output_dir/f'{name}-diagnostic.pt';torch.save(artifact,path)
        restored=construct(name);restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model']);restored.eval()
        with torch.no_grad():assert torch.equal(predictions(model,x),predictions(restored,x))
        run['checkpoint_roundtrip_exact']=True;save()
        del model,optimizer,restored,artifact;gc.collect()
    print('COMPLETE',args.output_dir/'comparison.json',flush=True)


if __name__=='__main__':main()
