from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

from experiments.runner import commands, ladder, parser

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/deployment'))
from robots.robocasa.robot_env import _configure_render_samples


class RenderSamplesTest(unittest.TestCase):
    def test_optional_setting_is_recorded_and_forwarded(self):
        args = ['run', '--preset', 'legacy', '--output', '/tmp/render-test']
        old = ladder(parser().parse_args(args))[0]
        self.assertNotIn('render_samples', old)
        new = ladder(parser().parse_args(args + ['--render-samples', '0']))[0]
        self.assertEqual(new['render_samples'], 0)
        server, planner = commands(new, Path('/tmp/render-test/trial'))
        self.assertEqual(server[server.index('--render-samples') + 1], '0')
        self.assertNotIn('--render-samples', planner)

    def test_context_rebuilt_once_and_again_after_reset(self):
        quality = SimpleNamespace(offsamples=4)
        context = SimpleNamespace(con=SimpleNamespace(offSamples=4, free=Mock()),
                                  gl_ctx=SimpleNamespace(make_current=Mock()))
        def rebuild():
            context.con.offSamples = quality.offsamples
        context._set_mujoco_context_and_buffers = Mock(side_effect=rebuild)
        sim = SimpleNamespace(model=SimpleNamespace(vis=SimpleNamespace(quality=quality)),
                              _render_context_offscreen=context)
        _configure_render_samples(sim, None)
        context.con.free.assert_not_called()
        _configure_render_samples(sim, 0)
        _configure_render_samples(sim, 0)
        context.con.free.assert_called_once()
        self.assertEqual(context.con.offSamples, 0)
        quality.offsamples = context.con.offSamples = 4
        _configure_render_samples(sim, 0)
        self.assertEqual(context.con.free.call_count, 2)


if __name__ == '__main__':
    unittest.main()
