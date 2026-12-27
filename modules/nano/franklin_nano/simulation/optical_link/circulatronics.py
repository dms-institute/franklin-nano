"""Published Circulatronics / SWED stimulation-only benchmark profile (Candidate 77).

Encodes the literature-reported parameters from Yadav, Sarkar et al.,
"A nonsurgical brain implant enabled through a cell-electronics hybrid for
focal neuromodulation", Nature Biotechnology (2025),
DOI: 10.1038/s41587-025-02809-3.

Provides quantitative gap ratios against Franklin's modeled 200 nm
bidirectional sensing/stimulation/PPRC node without conflating preclinical
stimulation-only literature data with validation of Franklin's design.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

CIRCULATRONICS_DOI = "10.1038/s41587-025-02809-3"


@dataclass(frozen=True)
class CirculatronicsProfile:
    """Published stimulation-only SWED parameters (literature_reference)."""

    citation: str = (
        "Yadav, Sarkar et al., Nature Biotechnology (2025), "
        "DOI: 10.1038/s41587-025-02809-3"
    )
    doi: str = CIRCULATRONICS_DOI
    evidence_class: str = "published_preclinical_mouse_stimulation_only"
    material_stack: str = "organic_semiconductor_pv_pedot_pss_heterostructure"
    delivery_mechanism: str = "iv_monocyte_hybrid_inflammation_homing"
    device_diameter_m: float = 10.0e-6
    device_thickness_m: float = 200.0e-9
    nir_wavelength_m: float = 792.0e-9
    irradiance_w_m2: float = 15.0e3  # 15 mW/mm^2
    pulse_width_s: float = 10.0e-3  # 10 ms
    pulse_freq_hz: float = 20.0  # 20 Hz
    spatial_precision_m: float = 30.0e-6  # ~30 um
    sensing_demonstrated: bool = False
    pprc_memory_demonstrated: bool = False
    preclinical_in_vivo_stimulation: bool = True
    non_inflammatory_targeting_demonstrated: bool = False
    human_clinical_validation: bool = False

    @property
    def projected_area_m2(self) -> float:
        r = self.device_diameter_m / 2.0
        return math.pi * r * r

    @property
    def duty_cycle(self) -> float:
        return self.pulse_width_s * self.pulse_freq_hz

    @property
    def average_irradiance_w_m2(self) -> float:
        return self.irradiance_w_m2 * self.duty_cycle

    @property
    def incident_peak_power_per_device_w(self) -> float:
        return self.irradiance_w_m2 * self.projected_area_m2

    @property
    def incident_pulse_energy_per_device_j(self) -> float:
        return self.incident_peak_power_per_device_w * self.pulse_width_s


def compare_with_franklin(
    *,
    swed: CirculatronicsProfile | None = None,
    franklin_copy_diameter_m: float,
    franklin_copies_per_site: int,
    franklin_site_spacing_m: float,
    franklin_pair_gap_mid_s: float,
    franklin_frame_period_s: float,
    franklin_channels_per_copy: int,
    franklin_coupled_strict_pass: int,
    franklin_coupled_total: int,
    franklin_pprc_dual_view_xor: float,
) -> dict[str, Any]:
    """Compare published SWED stimulation benchmark to Franklin's locked 200 nm model."""
    ref = swed if swed is not None else CirculatronicsProfile()
    if franklin_copy_diameter_m <= 0 or franklin_site_spacing_m <= 0:
        raise ValueError("Franklin dimensions must be positive")
    if franklin_pair_gap_mid_s <= 0 or franklin_frame_period_s <= 0:
        raise ValueError("Franklin timing parameters must be positive")

    copy_r = franklin_copy_diameter_m / 2.0
    copy_area_m2 = math.pi * copy_r * copy_r
    site_active_area_m2 = franklin_copies_per_site * copy_area_m2
    swed_area_m2 = ref.projected_area_m2

    # Photon energy at 792 nm NIR
    h_planck = 6.62607015e-34
    c_light = 299792458.0
    photon_j = h_planck * c_light / ref.nir_wavelength_m
    incident_photons_per_pulse = ref.incident_pulse_energy_per_device_j / photon_j

    # Compare the published SWED envelope against Franklin's target specifications.
    gap_ratios = dict(
        device_diameter_swed_over_franklin_copy=ref.device_diameter_m / franklin_copy_diameter_m,
        device_area_swed_over_franklin_copy=swed_area_m2 / copy_area_m2,
        device_area_swed_over_franklin_site_sum=swed_area_m2 / site_active_area_m2,
        spatial_precision_swed_over_franklin_spacing=(
            ref.spatial_precision_m / franklin_site_spacing_m
        ),
        pulse_width_swed_over_franklin_pair_gap=ref.pulse_width_s / franklin_pair_gap_mid_s,
        pulse_width_swed_over_franklin_frame=ref.pulse_width_s / franklin_frame_period_s,
    )

    capability_matrix = dict(
        surgery_free_iv_delivery=dict(
            circulatronics="demonstrated_in_mouse_inflamed_target",
            franklin_model="unresolved_missing",
        ),
        non_inflammatory_arbitrary_targeting=dict(
            circulatronics="not_demonstrated",
            franklin_model="assumed_placed_two_site",
        ),
        wireless_focal_stimulation=dict(
            circulatronics="demonstrated_in_mouse_30um_10ms_20hz",
            franklin_model=(
                f"simulated_only_{franklin_coupled_strict_pass}_of_{franklin_coupled_total}_strict"
            ),
        ),
        simultaneous_voltage_sensing=dict(
            circulatronics="not_demonstrated_future_work",
            franklin_model="simulated_only_2048_rep_eq_10us_frames",
        ),
        on_copy_optical_pprc_memory=dict(
            circulatronics="not_present",
            franklin_model=(
                f"simulated_assumed_material_{franklin_pprc_dual_view_xor * 100:.2f}pct_xor"
            ),
        ),
    )

    derived = dict(
        swed_projected_area_um2=swed_area_m2 * 1e12,
        franklin_copy_area_nm2=copy_area_m2 * 1e18,
        franklin_site_sum_area_um2=site_active_area_m2 * 1e12,
        swed_duty_cycle=ref.duty_cycle,
        swed_average_irradiance_mw_mm2=ref.average_irradiance_w_m2 / 1e3,
        swed_incident_peak_power_nw=ref.incident_peak_power_per_device_w * 1e9,
        swed_incident_pulse_energy_nj=ref.incident_pulse_energy_per_device_j * 1e9,
        swed_incident_photons_per_pulse=incident_photons_per_pulse,
    )

    return dict(
        source="Published Circulatronics/SWED stimulation-only benchmark vs Franklin 200 nm model",
        physical_validation=False,
        physical_test_ready=False,
        franklin_physical_validation=False,
        circulatronics_replaces_franklin_spec=False,
        swed_profile=asdict(ref),
        franklin_basis=dict(
            copy_diameter_m=franklin_copy_diameter_m,
            copies_per_site=franklin_copies_per_site,
            site_spacing_m=franklin_site_spacing_m,
            pair_gap_mid_s=franklin_pair_gap_mid_s,
            frame_period_s=franklin_frame_period_s,
            channels_per_copy=franklin_channels_per_copy,
            coupled72_strict_pass=franklin_coupled_strict_pass,
            coupled72_total=franklin_coupled_total,
            pprc74_dual_view_xor=franklin_pprc_dual_view_xor,
        ),
        derived=derived,
        gap_ratios=gap_ratios,
        capability_matrix=capability_matrix,
        unresolved_gaps_for_franklin=[
            "Voltage sensing/recording on the same nanoscale device",
            "50x lateral miniaturization (10 um SWED -> 200 nm Franklin copy)",
            "200x faster actuation timing (10 ms SWED pulse -> 50 us target gap)",
            "6x finer two-site spatial selectivity (30 um -> 5 um)",
            "Non-inflammatory targeting beyond monocyte inflammation homing",
            "Physical material for cooperative pair-emission PPRC memory",
        ],
    )
