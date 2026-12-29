import math
import random
import sys
import types
import unittest


def _ensure_numba_stub():
    """Provide a minimal numba.cuda stub when running tests without a GPU/numba."""
    try:
        import numba  # noqa: F401
        import numpy  # noqa: F401
        return False
    except ImportError:
        class _Idx:
            x = 0

        class _Dim:
            x = 1

        sys.modules["numba"] = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                jit=lambda f: f,
                threadIdx=_Idx(),
                blockIdx=_Idx(),
                blockDim=_Dim(),
                gridDim=_Dim(),
            )
        )
        sys.modules["numpy"] = types.SimpleNamespace()
        return True


_USING_STUB = _ensure_numba_stub()

import main  # noqa: E402


class _Array2D:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, k):
        return self.data[k[0]][k[1]]

    def __setitem__(self, k, v):
        self.data[k[0]][k[1]] = v


class _Array3D:
    def __init__(self, s, t, n):
        self.data = [[[0.0] * n for _ in range(t)] for _ in range(s)]

    def __getitem__(self, k):
        return self.data[k[0]][k[1]][k[2]]

    def __setitem__(self, k, v):
        self.data[k[0]][k[1]][k[2]] = v


class TestMassBalance(unittest.TestCase):
    def _run_kernel(
        self,
        precip,
        et,
        temp,
        area,
        init_states,
        bedrock,
        top_por,
        bot_por,
        ksat_top,
        ksat_bot,
        td_factor,
        params,
    ):
        nhills = len(area)
        timesteps = len(precip)
        static = list(init_states["static"])
        surface = list(init_states["surface"])
        toplayer = list(init_states["toplayer"])
        bottomlayer = list(init_states["bottomlayer"])
        swe = list(init_states["swe"])
        bedrock_arr = list(bedrock)

        model_out = _Array3D(main.get_n_outputs(), timesteps, nhills)
        main.hlm_kernel(
            timesteps,
            nhills,
            model_out,
            _Array2D(precip),
            _Array2D(et),
            _Array2D(temp),
            area,
            static,
            surface,
            toplayer,
            bottomlayer,
            swe,
            bedrock_arr,
            top_por,
            bot_por,
            ksat_top,
            ksat_bot,
            td_factor,
            _Array2D(params),
        )
        return model_out, {
            "static": static,
            "surface": surface,
            "toplayer": toplayer,
            "bottomlayer": bottomlayer,
            "swe": swe,
            "bedrock": bedrock_arr,
        }

    def _assert_mass_balance(
        self,
        precip,
        et,
        temp,
        area,
        init_states,
        bedrock,
        top_por,
        bot_por,
        ksat_top,
        ksat_bot,
        td_factor,
        params,
    ):
        nhills = len(area)
        timesteps = len(precip)
        init_total = [
            area[i]
            * (
                init_states["static"][i]
                + init_states["surface"][i]
                + init_states["toplayer"][i]
                + init_states["bottomlayer"][i]
                + init_states["swe"][i]
            )
            for i in range(nhills)
        ]

        model_out, final = self._run_kernel(
            precip,
            et,
            temp,
            area,
            init_states,
            bedrock,
            top_por,
            bot_por,
            ksat_top,
            ksat_bot,
            td_factor,
            params,
        )

        self.assertEqual(final["bedrock"], list(bedrock))

        for i in range(nhills):
            final_total = area[i] * (
                final["static"][i]
                + final["surface"][i]
                + final["toplayer"][i]
                + final["bottomlayer"][i]
                + final["swe"][i]
            )
            sum_p = (
                sum(model_out[main.STATE_PRECIP, t, i] for t in range(timesteps))
                / 1000.0
            )
            sum_et = (
                sum(model_out[main.STATE_ACTUALET, t, i] for t in range(timesteps))
                / 1000.0
            )
            sum_q = (
                sum(model_out[main.STATE_RUNOFF, t, i] for t in range(timesteps))
                * 3600.0
            )
            err = abs((final_total - init_total[i]) - (sum_p - sum_et - sum_q))
            self.assertLess(err, 1e-9)

            for t in range(timesteps):
                q_tot = model_out[main.STATE_RUNOFF, t, i]
                q_sum = (
                    model_out[main.STATE_SURFACE_FLOW, t, i]
                    + model_out[main.STATE_INTERFLOW, t, i]
                    + model_out[main.STATE_TDFLOW, t, i]
                    + model_out[main.STATE_BASEFLOW, t, i]
                )
                self.assertAlmostEqual(q_tot, q_sum, places=12)
                for s_idx in range(main.get_n_outputs()):
                    self.assertTrue(math.isfinite(model_out[s_idx, t, i]))

    def test_overfilled_initial_states(self):
        rng = random.Random(42)
        T = 200
        self._assert_mass_balance(
            precip=[[rng.uniform(0, 5)] for _ in range(T)],
            et=[[rng.uniform(1, 700)] for _ in range(T)],
            temp=[[rng.uniform(-5, 15)] for _ in range(T)],
            area=[42.5],
            init_states={
                "static": [1.0],
                "surface": [0.0],
                "toplayer": [1.0],
                "bottomlayer": [1.0],
                "swe": [1.0],
            },
            bedrock=[1.5],
            top_por=[0.5],
            bot_por=[0.5],
            ksat_top=[8.0],
            ksat_bot=[6.0],
            td_factor=[1.0],
            params=[[v] for v in [0.15, 0.01, 0.01, 0.01, 0.1, 1.4, 2, 2, 2, 2, 0.0, 1.0, 1.0, 1.0]],
        )

    def test_extreme_outflow_factors_tiled_and_nontiled(self):
        rng = random.Random(7)
        T = 200
        self._assert_mass_balance(
            precip=[[rng.uniform(0, 20), rng.uniform(0, 20)] for _ in range(T)],
            et=[[rng.uniform(0, 50), rng.uniform(0, 50)] for _ in range(T)],
            temp=[[rng.uniform(-3, 25), rng.uniform(-3, 25)] for _ in range(T)],
            area=[10.0, 100.0],
            init_states={
                "static": [0.5, 0.2],
                "surface": [0.3, 0.4],
                "toplayer": [0.2, 0.1],
                "bottomlayer": [0.8, 0.8],
                "swe": [0.5, 0.5],
            },
            bedrock=[1.2, 1.2],
            top_por=[0.4, 0.4],
            bot_por=[0.4, 0.4],
            ksat_top=[10.0, 10.0],
            ksat_bot=[10.0, 10.0],
            td_factor=[0.9, 0.1],
            params=[[v, v] for v in [0.15, 5.0, 5.0, 5.0, 5.0, 0.8, 0.5, 0.5, 0.5, 0.5, -2.0, 10.0, 1.0, 1.0]],
        )

    def test_negative_temperature_limit_snowmelt(self):
        T = 100
        self._assert_mass_balance(
            precip=[[2.0 if t % 3 == 0 else 0.0] for t in range(T)],
            et=[[0.5] for _ in range(T)],
            temp=[[-1.0] for _ in range(T)],
            area=[25.0],
            init_states={
                "static": [0.0],
                "surface": [0.0],
                "toplayer": [0.0],
                "bottomlayer": [0.0],
                "swe": [0.2],
            },
            bedrock=[1.0],
            top_por=[0.4],
            bot_por=[0.4],
            ksat_top=[5.0],
            ksat_bot=[5.0],
            td_factor=[0.5],
            params=[[v] for v in [0.1, 0.2, 0.2, 0.2, 0.2, 0.5, 1.5, 1.5, 1.5, 1.5, -2.0, 5.0, 1.0, 1.0]],
        )

    def test_geometry_and_negative_forcing_bounds(self):
        rng = random.Random(99)
        T = 100
        self._assert_mass_balance(
            precip=[[-5.0 if t % 5 == 0 else 3.0 for _ in range(3)] for t in range(T)],
            et=[[-2.0 if t % 7 == 0 else 4.0 for _ in range(3)] for t in range(T)],
            temp=[[rng.uniform(-10, 10) for _ in range(3)] for _ in range(T)],
            area=[15.0, 30.0, 50.0],
            init_states={
                "static": [0.3, 0.1, 0.1],
                "surface": [0.0, 0.1, 0.0],
                "toplayer": [0.0, 0.05, 0.2],
                "bottomlayer": [0.0, 0.3, 0.5],
                "swe": [0.0, 0.1, 0.2],
            },
            bedrock=[0.05, 1.0, 0.5],
            top_por=[0.4, 0.4, 0.4],
            bot_por=[0.4, 0.4, 0.4],
            ksat_top=[8.0, 8.0, 8.0],
            ksat_bot=[6.0, 6.0, 6.0],
            td_factor=[0.8, 0.8, 0.8],
            params=[
                [0.15, 0.15, 0.15],
                [0.1, 0.1, 0.1],
                [0.1, 0.1, 0.1],
                [0.1, 0.1, 0.1],
                [0.1, 0.1, 0.1],
                [0.05, 0.02, 2.50],
                [2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
        )


if __name__ == "__main__":
    unittest.main()
