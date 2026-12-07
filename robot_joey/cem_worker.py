"""Single-view, translation-only adapter for the repository's goal-image planner."""
import argparse
import os
import sys

import numpy as np
from robot_joey.model_pipe import ArrayStream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--weights', default='world_model.pth.tar')
    parser.add_argument('--goal', required=True, help='RGB goal image from the same camera')
    parser.add_argument('--embodiment', required=True)
    parser.add_argument('--camera-id', type=int, required=True, help='Training view-map ID')
    parser.add_argument('--size', type=int, nargs=2, default=(240, 320), metavar=('HEIGHT', 'WIDTH'))
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--horizon', type=int, default=2)
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument('--max-delta-m', type=float, default=0.02)
    args = parser.parse_args()
    if (args.samples < 3 or min(args.horizon, args.iterations, *args.size) < 1
            or not np.isfinite(args.max_delta_m) or args.max_delta_m <= 0):
        parser.error('need >=3 samples, positive dimensions and a finite positive displacement bound')

    # Keep prints and native library diagnostics separate from the binary pipe.
    output = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import torch
    from PIL import Image
    from app.robo_jepa.world_model import WorldModel, WorldModelState
    from app.robo_jepa.mpc.mpc_utils import l1
    from experiments.planner_cem import cem

    with Image.open(args.goal) as im:
        goal_rgb = np.array(im.convert('RGB'))
    model = WorldModel.load_pretrained(args.checkpoint, weights_filename=args.weights,
                                       load_decoder=False, device='cuda')
    predictor = model.transition_model
    names = predictor.embodiment_list
    embodiment_id = torch.tensor([[names.index(args.embodiment)]])
    # This adapter uses the repository's Cartesian planner action packing.
    # Only this released embodiment has a verified zero-proprio Cartesian path.
    if args.embodiment != 'franka_omron':
        raise ValueError('Joey action/state mapping must be supplied by the fine-tuned branch; '
                         'this baseline adapter supports franka_omron only')
    states = torch.zeros(1, 1, 7) if predictor.state_tokens else None
    view = torch.tensor([[args.camera_id]])

    def encode(rgb):
        return model.encode(rgb[None], size=tuple(args.size), device='cuda',
                            dtype=torch.float16)[:, None, None].float()

    with torch.inference_mode():
        goal = encode(goal_rgb)
        output.write(b'READY\n')
        output.flush()
        while sys.stdin.buffer.peek(1):
            rgb = np.lib.format.read_array(ArrayStream(sys.stdin.buffer), allow_pickle=False)
            state = WorldModelState.from_features(encode(rgb).cpu(), states=states,
                                                  view_map=view, embodiment_ids=embodiment_id)
            with torch.autocast('cuda', dtype=torch.float16):
                _, means, _ = cem(model, state, goal, objective=l1, samples=args.samples,
                                  rollout=args.horizon, total_steps=args.horizon,
                                  cem_steps=args.iterations, maxnorm=args.max_delta_m,
                                  translation_only=True, use_gripper=False)
            delta = means[-1][0, :3].cpu().numpy()
            if not np.isfinite(delta).all() or np.linalg.norm(delta) > args.max_delta_m + 1e-6:
                raise ValueError('planner produced an invalid translation')
            np.save(ArrayStream(output), delta, allow_pickle=False)
            output.flush()


if __name__ == '__main__':
    main()
