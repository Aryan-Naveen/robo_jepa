"""Score a bounded Joey translation and a hold using a saved RGB observation. No ROS I/O."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from app.robo_jepa.world_model import WorldModel, WorldModelState
from app.robo_jepa.mpc import mpc_utils
from experiments.planner_cem import Scorer
from scripts.finetuning.goal_offset_head import OffsetHead, OffsetObjective, load_head as load_offset_head
from scripts.finetuning.progress_head import ProgressObjective, load_head


CEM_HORIZON = 4
CEM_CANDIDATES = 64
CEM_BATCH_SIZE = 4


HEAD_FILES = {'progress': 'progress_head.pt', 'offset': 'goal_offset_head.pt'}


def load_model(checkpoint, head_type='progress'):
    wm = WorldModel.load_pretrained(str(checkpoint), load_decoder=False, device='cuda')
    wm.eval()
    loader = load_offset_head if head_type == 'offset' else load_head
    head = loader(checkpoint / HEAD_FILES[head_type])
    def encode(path):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        return wm.encode(rgb[None], size=(240,320), dtype=torch.bfloat16)[:, None, None].float()

    return wm, head, encode


def plan(model, image, pose, goal_features, seed, *, start_features=None, latent_dir=None):
    wm, head, encode = model
    np.random.seed(seed)
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        current = encode(image)
        goal = goal_features if goal_features is not None else current
        if isinstance(head, OffsetHead):
            objective = OffsetObjective(head)
        else:
            objective = ProgressObjective(head, current if start_features is None else start_features, 0.2)
        state = WorldModelState.from_features(current.cpu(), states=torch.tensor(pose).float().reshape(1,1,7),
                    view_map=torch.tensor([[3]]), embodiment_ids=torch.tensor([[list(wm.model.embodiment_list).index('franka')]]))
        _, means, _ = mpc_utils.cem(wm, state, goal, rollout=CEM_HORIZON, cem_steps=3,
                samples=CEM_BATCH_SIZE, num_batches=CEM_CANDIDATES // CEM_BATCH_SIZE,
                cutoff=.75, maxnorm=.02, robot_init_std=.01, translation_only=True, use_gripper=False,
                proposal_distribution='gaussian', final_selection='best', stage_cost_weight=.5,
                objective=objective, device='cuda', use_cache=True)
        plan = means[-1].cpu().float()
        scorer = Scorer(wm, state, goal, objective, CEM_HORIZON, 1, 'cuda', True, stage_cost_weight=.5)
        features = [] if latent_dir is not None else None
        scores = scorer(torch.stack([plan, torch.zeros_like(plan)]), first_step_features=features).sum(1).flatten()
        if features is not None:
            # The first candidate is the selected trajectory; the second is hold.
            torch.save({"before": current[0, 0, 0].detach().cpu().clone(),
                        "predicted": features[0][0, 0, 0].clone(),
                        "action": plan[0].clone()}, latent_dir / "prediction.pt")
    if not torch.isfinite(scores).all() or not torch.isfinite(plan).all() or (plan[:,:3].norm(dim=1) > .020001).any():
        raise ValueError('Invalid scores or translation')
    return plan, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--head', choices=HEAD_FILES, default='progress')
    p.add_argument('--start-image', type=Path, help='Trial start frame for the progress head (defaults to the input image)')
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--goal', type=Path)
    p.add_argument('--state', nargs=7, type=float, metavar=('X','Y','Z','RX','RY','RZ','CLOSED'))
    p.add_argument('--state-source', default='supplied', help='Provenance of an explicitly supplied state')
    p.add_argument('--smoke-test', action='store_true', help='Allow same-image goal and a synthetic state')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args()
    if (args.goal is None or args.state is None) and not args.smoke_test:
        p.error('provide --goal and --state for a task-conditioned check')
    pose = args.state if args.state is not None else [0.30, 0., 0.25, 0., 0., 0., 1.]
    if not np.isfinite(pose).all() or not 0 <= pose[-1] <= 1:
        p.error('invalid state: expected finite xyz/euler and closedness in [0,1]')
    model = load_model(args.checkpoint, args.head)
    with torch.inference_mode():
        goal = model[2](args.goal) if args.goal else None
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        start = model[2](args.start_image) if args.start_image and args.head == 'progress' else None
    candidate, scores = plan(model, args.image, pose, goal, args.seed, start_features=start)
    report = dict(image=str(args.image), goal=str(args.goal or args.image),
                  goal_source='supplied' if args.goal else 'same observation (diagnostic)',
                  state=pose, state_source=args.state_source if args.state else 'synthetic (diagnostic)',
                  head=args.head, progress_start_image=str(args.start_image or args.image) if args.head == 'progress' else None,
                  checkpoint=str(args.checkpoint), seed=args.seed, frame='base_link',
                  plan_xyz_m=candidate[:,:3].tolist(), score_plan=scores[0].item(), score_hold=scores[1].item(),
                  cem_first_delta_m=candidate[0,:3].tolist(),
                  selected='cem' if scores[0] > scores[1] else 'hold',
                  first_delta_m=candidate[0,:3].tolist() if scores[0] > scores[1] else [0., 0., 0.],
                  published=False)
    result = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(result+'\n')
    print(result)


if __name__ == '__main__':
    main()
