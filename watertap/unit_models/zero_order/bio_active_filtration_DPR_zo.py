#################################################################################
# WaterTAP Copyright (c) 2020-2024, The Regents of the University of California,
# through Lawrence Berkeley National Laboratory, Oak Ridge National Laboratory,
# National Renewable Energy Laboratory, and National Energy Technology
# Laboratory (subject to receipt of any required approvals from the U.S. Dept.
# of Energy). All rights reserved.
#
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license
# information, respectively. These files are also available online at the URL
# "https://github.com/watertap-org/watertap/"
#################################################################################
"""
This module contains a zero-order representation of a biologically active
filtration unit operation. The whole flowsheet must contain ozonation_DPR process in prior to this m.
"""

import pyomo.environ as pyo
from pyomo.common.config import ConfigBlock, ConfigValue
from idaes.core.util.exceptions import ConfigurationError
from pyomo.environ import units as pyunits, Var
from pyomo.environ import Reference
from idaes.core import declare_process_block_class
from watertap.core import build_sido, constant_intensity, ZeroOrderBaseData

# Some more information about this module
__author__ = "Inhyeong Jeon"


@declare_process_block_class("BioActiveFiltrationDPRZO")
class BioActiveFiltrationDPRZOData(ZeroOrderBaseData):
    """
    Zero-Order m for a Biologically Active Filtration unit operation.
    """

    CONFIG = ZeroOrderBaseData.CONFIG()

    CONFIG.declare("state", ConfigValue(
        default=None,
        domain=str,
        description="State",
    ))

    def build(self):
        super().build()
        self._tech_type = "bio_active_filtration_DPR"
        build_sido(self)

        if "toc" not in self.config.property_package.config.solute_list:
            raise ConfigurationError(
                "toc must be in solute list"
            )

        self.EBCT = Var(
            self.flowsheet().time, units=pyunits.minute, doc="Empty bed contact time"
        )

        self.bed_depth = Var(
            self.flowsheet().time, initialize=3, bounds=(0, None), units=pyunits.m,
            doc="Media bed depth h",
        )

        self.filtration_velocity = Var(
            self.flowsheet().time, initialize=10, bounds=(0, None), units=pyunits.m / pyunits.hour,
            doc="Filtration (surface loading) velocity v",
        )

        self.bed_area = Var(
            self.flowsheet().time, initialize=100, bounds=(0, None), units=pyunits.m ** 2,
            doc="Total filter surface area A",
        )

        self.energy_electric_flow_vol_inlet = Var(
            units=pyunits.kWh / pyunits.m ** 3,
            doc="Electricity intensity with respect to inlet flowrate of unit",
        )

        self._fixed_perf_vars.append(self.energy_electric_flow_vol_inlet)

        # self.O3toTOC = Var(self.flowsheet().time, units=pyunits.dimensionless, doc="O3:TOC passed from ozone")

        self.electricity = Var(
            self.flowsheet().time,
            initialize=1,
            bounds=(0, None),
            units=pyunits.kW,
            doc="BAF power demand",
        )

        self.activated_carbon = Var(
            self.flowsheet().time,
            initialize=1,
            bounds=(0, None),
            units=pyunits.kg / pyunits.year,
            doc="Activated carbon demand",
        )

        @self.Constraint(self.flowsheet().time, doc="BAF power constraint")
        def electricity_constraint(b, t):  # unit=kWh/h=kW
            return b.electricity[t] == (
                    b.energy_electric_flow_vol_inlet *
                    pyunits.convert(
                        b.properties_in[t].flow_vol,
                        to_units=pyunits.m ** 3 / pyunits.hour
                    )
            )

        # Design degrees of freedom (h, v, A, EBCT):
        #   Q = A*v and v = h/EBCT  ->  bed volume A*h = Q*EBCT.
        #   Costs:
        #     capex (1) structure/backwash/intermediate : f(A)  (Plumlee, see cost_BAF)
        #     capex (2) initial carbon charge           : A*h*density*price = Q*EBCT*...
        #     opex  carbon replacement                  : A*h*density / replacement_interval
        #     opex  electricity                         : intensity * Q
        #   Plumlee's cost functions were built at one loading rate (v_ref = 9.78 m/h,
        #   4 gpm/ft2) for EBCT 10 and 20 min with identical structure cost: the filter
        #   area is the same and only the bed depth differs (5.35 vs 10.7 ft). The
        #   structure cost therefore scales with A, not with bed volume.
        #   Design rule (enforced by bounds in the flowsheet, v <= v_ref, h <= h_max):
        #   only capex (1) depends on A, so the optimizer keeps A as small as it can,
        #   i.e. v as large as allowed:
        #     v = min(v_ref, h_max/EBCT)
        #   Up to EBCT = h_max/v_ref the bed simply deepens at the Plumlee loading rate;
        #   beyond it the depth sits at h_max and the loading rate is lowered, which
        #   enlarges A and hence the structure cost.
        self.v_ref = pyo.Param(
            initialize=9.78, units=pyunits.m / pyunits.hour, mutable=True,
            doc="Plumlee design loading rate (4 gpm/ft2); upper bound on v in the flowsheet",
        )

        @self.Constraint(self.flowsheet().time, doc="Q = A * v")
        def area_constraint(b, t):
            return b.properties_in[t].flow_vol == pyunits.convert(
                b.bed_area[t] * b.filtration_velocity[t],
                to_units=pyunits.m ** 3 / pyunits.s
            )

        @self.Constraint(self.flowsheet().time, doc="v = h / EBCT")
        def velocity_constraint(b, t):
            return b.filtration_velocity[t] == pyunits.convert(
                b.bed_depth[t] / b.EBCT[t],
                to_units=pyunits.m / pyunits.hour
            )

        # Carbon density
        self.carbon_density = pyo.Param(
            initialize=450, units=pyunits.kg / pyunits.m ** 3, mutable=True,
            doc="Bulk density of the BAF carbon media (0.45 g/cm3)",
        )

        # Time period for replacement
        self.replacement_interval = pyo.Param(
            initialize=8, units=pyunits.year, mutable=True,
            doc="Carbon media replacement interval",
        )

        @self.Expression(self.flowsheet().time, doc="Carbon mass in the filter bed [kg]")
        def carbon_mass(b, t):
            return b.bed_area[t] * b.bed_depth[t] * b.carbon_density

        @self.Constraint(self.flowsheet().time, doc="Activated carbon consumption [kg/year]")
        def activated_carbon_constraint(b, t):
            # Whole bed (A * h) replaced once per replacement interval
            return b.activated_carbon[t] == b.carbon_mass[t] / b.replacement_interval

        # # self._perf_var_dict["Electricity Intensity"] = self.energy_electric_flow_vol_inlet
        # constant_intensity(self)

    @property
    def default_costing_method(self):
        return self.cost_BAF

    @staticmethod
    def cost_BAF(blk):
        """
        General method for costing BAF addition. Capital cost is the sum of
        (1) structure + backwash + intermediate pumping (Plumlee et al.), and
        (2) the initial carbon charge, A * h * density * carbon unit price.
        Plumlee's equation (1), 0.2087*Q[MGD] + 1.1643 [MUSD_2014], was built at a
        single loading rate (9.78 m/h, 4 gpm/ft2), where 1 MGD corresponds to
        16.127 m2 of filter area. It is therefore applied as a linear function of
        filter area: 0.012941 [MUSD_2014/m2] * A + 1.1643 [MUSD_2014].
        """
        t0 = blk.flowsheet().time.first()

        base_currency = blk.config.flowsheet_costing_block.base_currency

        # (1) structure + backwash + intermediate from Plumlee, linear in filter area A.
        # 0.012941 MUSD/m2 = 0.2087 MUSD/MGD / (16.127 m2/MGD at 9.78 m/h).
        structure_cost = (
                (
                        0.012941 * (pyunits.MUSD_2014 / pyunits.m ** 2) * blk.unit_model.bed_area[t0]
                        + 1.1643 * pyunits.MUSD_2014
                )
                / 1.3 # the above equation is equipment cost + 30% installation, therefore, here we divide it by 1.3 for the consistency
        )

        # (2) initial carbon charge
        initial_charge_cost = (
                blk.unit_model.carbon_mass[t0]
                * blk.config.flowsheet_costing_block.activated_carbon_cost
        )

        expr = (
                pyo.units.convert(structure_cost, to_units=base_currency)
                + pyo.units.convert(initial_charge_cost, to_units=base_currency)
        )

        # Get parameter dict from database
        parameter_dict = blk.unit_model.config.database.get_unit_operation_parameters(
            blk.unit_model._tech_type, subtype=blk.unit_model.config.process_subtype
        )

        # Add cost variable
        blk.capital_cost = pyo.Var(
            initialize=1,
            units=blk.config.flowsheet_costing_block.base_currency,
            bounds=(0, None),
            doc="Capital cost of unit operation",
        )

        # Determine if a costing factor is required
        blk.costing_package.add_cost_factor(
            blk, "TIC"
        )

        blk.capital_cost_constraint = pyo.Constraint(
            expr=blk.capital_cost == blk.cost_factor * expr
        )

        # Register flows
        blk.config.flowsheet_costing_block.cost_flow(
            blk.unit_model.electricity[t0], "electricity"
        )

        blk.config.flowsheet_costing_block.cost_flow(
            blk.unit_model.activated_carbon[t0], "activated_carbon"
        )
