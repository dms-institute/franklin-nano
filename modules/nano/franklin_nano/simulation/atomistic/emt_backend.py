"""Optional bulk FCC material backend. No generic force-field fallback."""

from importlib.util import find_spec

from ..ladder import Level


class MetalBackend:
    level = Level.ATOMISTIC
    name = "atomistic:ase-emt-fcc"

    def availability(self):
        if find_spec("ase") is None:
            return False, "Install franklin-nano[atomistic]"
        try:
            from ase.md.velocitydistribution import thermalize_momenta
        except ImportError as exc:
            return False, str(exc)
        return callable(thermalize_momenta), ""

    def produces(self):
        return frozenset(
            {"fcc_static_lattice_A", "fcc_static_bulk_GPa", "fcc_nve_samples"}
        )

    def requires(self):
        return frozenset()

    def cost_seconds(self, system, question):
        return 15.0 if question.observable == "fcc_nve_samples" else 3.0

    def expected_sigma(self, system, question):
        # Planning heuristic only. No uncertainty calibration implied.
        return 0.1

    def run(self, system, question, inputs):
        from .metals import dynamics, equation_of_state

        if len(system.species) != 1 or system.species[0].kind != "element":
            raise ValueError("Expected a single FCC element")
        symbol = system.species[0].name
        fit = equation_of_state(symbol, question.context["center_A"])
        result = {
            "fcc_static_lattice_A": fit["lattice_A"],
            "fcc_static_bulk_GPa": fit["bulk_GPa"],
        }
        if question.observable == "fcc_nve_samples":
            result["fcc_nve_samples"] = dynamics(
                symbol,
                fit["lattice_A"],
                temperature_K=question.context.get("temperature_K", 298.15),
                seed=question.context.get("seed", 1),
            ).tolist()
        return result
