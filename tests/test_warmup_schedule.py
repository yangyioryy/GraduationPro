"""Paper trials must not compress the 100-epoch schedule into five epochs."""
from options import build_parser


def test_short_paper_trial_keeps_full_scheduler_horizon():
    args = build_parser().parse_args(['--preset','paper','--epochs','5','--batch-size','8'])
    assert args.scheduler == 'warmup_cosine'
    assert args.epochs == 5
    assert args.schedule_epochs == 100
    assert (args.warmup_epochs,args.warmup_start_factor,args.min_lr) == (3,.01,1e-6)
    assert (args.optimizer,args.learning_rate,args.weight_decay,args.prior_mode) == ('adam',.001,.1,'raw')
