"""
This file is part of VISIR-2.
VISIR-2 is a free ship weather routing model that utilises a graph-search method: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
VISIR-2 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with VISIR-2. If not, see <https://www.gnu.org/licenses/>

Copyright (C) 2023-2026  CMCC Foundation - Euro-Mediterranean Center on Climate Change, Italy.
"""

import numpy as np

from Navi.VesselClasses.MotorboatClass import MotorboatClass
from Utilita.ai_utils import neural_network_timestepwise_model, neural_network_alltimesteps_model
from Utilita.bspline_utils import bspline_alltimesteps_model, bspline_timestepwise_model
from Utilita.SyRegr_utils import SyRegr_alltimesteps_model, SyRegr_timestepwise_model
from Utilita.fittingFunctions import logistic_dn, tanh_up
from Utilita.readConstatsFile import read_const_speed


class UniZdMotorboatClass(MotorboatClass):
    """
        UniZdMotorboat class implements MotorboatClass
        It also extends MotorboatClass with unizd-specific variables and methods
        """

    def __init__(self, ship_id, data_dict, check=1):
        # define available evaluation type
        eval_types = ['n', 'c', 's', 'r']
        # SUPERSPEED1
        # self.STW_conv_fact = 27 / 19  # Vact / Vzd
        # Bergenfjord
        # self.STW_conv_fact = 21.5 / 19
        self.STW_conv_fact = 1
        # self.STW_conv_fact = 1 # Vact / Vzd
        # self.CO2_conv_fact = self.STW_conv_fact ** 3  # vact / Vzd
        # self.CO2_conv_fact = 24000/4000 #self.STW_conv_fact ** 3  # vact / Vzd
        self.CO2_conv_fact = 1
        # call constructor of MotorboatClass
        super().__init__(ship_id, data_dict, eval_types, check=check)
        # define a dictionary of functions (aka models)
        self.models_dict = {
            'all-timesteps': {
                'n': neural_network_alltimesteps_model,
                's': bspline_alltimesteps_model,
                'c': self.fit_cascade_alltimesteps_model,
                'r': SyRegr_alltimesteps_model
            },
            'timestep-wise': {
                'n': neural_network_timestepwise_model,
                's': bspline_timestepwise_model,
                'c': self.fit_cascade_timestepwise_model,
                'r': SyRegr_timestepwise_model
            }
        }

    def STW_model(self, eval_type='n', timestep_wise=False):
        self.check_eval_type(eval_type)
        choosen_model = self.get_model(timestep_wise, eval_type)
        stw_ret = None
        if eval_type == 'c':
            stw_ret = choosen_model('STW')
        elif eval_type == 's':
            stw_ret = choosen_model(self.psi, self.Hs, 'STW', self.ship_id, EngLoad=self.EngLoad)
        elif eval_type == 'n':
            stw_ret = choosen_model(self.nn_data_dict, self.nn_input_order, 'STW', self.ship_id)
        elif eval_type == 'r':
            stw_ret = choosen_model(self.OLS_data_dict, 'STW', self.STW_fun, self.env_field_vars, self.is_input_scaled)

        return self.STW_conv_fact * stw_ret

    def CO2rate_model(self, eval_type='n', timestep_wise=False):
        const_speed = read_const_speed()

        if const_speed > 0:
            print('[WARNING] Using constant speed in CO2rate')
            eval_type = 'r'
            choosen_model = self.get_model(timestep_wise, eval_type)
            self.OLS_data_dict['STW'] = const_speed * np.ones_like(self.OLS_data_dict['alpha'])
            CO2_ret = choosen_model(self.OLS_data_dict, 'CO2rate', self.CO2rate_given_STW_fun, self.env_field_vars, self.is_input_scaled)
        else:
            self.check_eval_type(eval_type)
            choosen_model = self.get_model(timestep_wise, eval_type)
            CO2_ret = None
            if eval_type == 'c':
                CO2_ret = choosen_model('CO2rate')
            elif eval_type == 's':
                CO2_ret = choosen_model(self.psi, self.Hs, 'CO2rate', self.ship_id, EngLoad=self.EngLoad)
            elif eval_type == 'n':
                CO2_ret = choosen_model(self.nn_data_dict, self.nn_input_order, 'CO2rate', self.ship_id)
            elif eval_type == 'r':
                CO2_ret = choosen_model(self.OLS_data_dict, 'CO2rate', self.CO2rate_fun, self.env_field_vars, self.is_input_scaled)


        return self.CO2_conv_fact * CO2_ret

    def Load_model(self):
        const_speed = read_const_speed()
        eval_type = 'r'
        choosen_model = self.get_model(False, eval_type)
        self.OLS_data_dict['STW'] = const_speed * np.ones_like(self.OLS_data_dict['alpha'])
        return choosen_model(self.OLS_data_dict, 'Load', self.Load_given_STW_fun, self.env_field_vars, self.is_input_scaled)

    def get_cascade_SFOC_coeffs(self):
        a_a = np.polyval([3.00561532e-04, 7.60728231e-05, -1.83651547e-04], self.cos_psi)
        b_a = np.polyval([-0.00117903, -0.00068509, 0.00047233], self.cos_psi)
        c_a = np.polyval([0.00063929, -0.00015514, 0.00683964], self.cos_psi)
        a_b = np.polyval([-0.05716649, -0.01432622, 0.03363052], self.cos_psi)
        b_b = np.polyval([0.22113117, 0.13905131, -0.0552825], self.cos_psi)
        c_b = np.polyval([-0.11440572, 0.0222812, -1.6918823], self.cos_psi)
        a_c = np.polyval([2.7228185, 0.69673505, -1.52704931], self.cos_psi)
        b_c = np.polyval([-10.37432177, -7.16445414, 0.818114], self.cos_psi)
        c_c = np.polyval([5.07696851, -0.66681664, 289.61695334], self.cos_psi)
        a = np.polyval([a_a, b_a, c_a], self.Hs)
        b = np.polyval([a_b, b_b, c_b], self.Hs)
        c = np.polyval([a_c, b_c, c_c], self.Hs)

        return a, b, c

    def SFOC_model(self):
        a, b, c = self.get_cascade_SFOC_coeffs()
        SFOC = np.polyval([a, b, c], self.EngLoad)
        return SFOC

    def get_cascade_power_coeffs(self):
        y0_a = np.polyval([-0.00875304, 0.02374618, 1.53450977], self.cos_psi)
        yInf_a = np.polyval([-0.07273536, -0.1895965, 1.23787222], self.cos_psi)
        m_a = np.polyval([-0.22126293, -0.17221462, 2.44693788], self.cos_psi)
        w_a = np.polyval([-0.13693015, 0.06643774, 0.4033768], self.cos_psi)
        y0_b = np.polyval([1.41687083, -3.98478209, -170.5443016], self.cos_psi)
        yInf_b = np.polyval([14.49969584, 29.14604679, -126.50665565], self.cos_psi)
        m_b = np.polyval([-0.20044896, -0.15814923, 2.41582995], self.cos_psi)
        w_b = np.polyval([-0.12814826, 0.06530189, 0.39237898], self.cos_psi)
        y0_c = np.polyval([-52.21711579, 165.00488049, 5528.95748488], self.cos_psi)
        yInf_c = np.polyval([-693.57064539, -1034.86864371, 4058.74094662], self.cos_psi)
        m_c = np.polyval([-0.17979227, -0.13787127, 2.39873728], self.cos_psi)
        w_c = np.polyval([-0.11063389, 0.066657, 0.36955822], self.cos_psi)
        a = logistic_dn(self.Hs, y0_a, yInf_a, m_a, w_a)
        b = logistic_dn(self.Hs, y0_b, yInf_b, m_b, w_b)
        c = logistic_dn(self.Hs, y0_c, yInf_c, m_c, w_c)

        return a, b, c

    def power_model(self):
        a, b, c = self.get_cascade_power_coeffs()
        power = np.polyval([a, b, c], self.EngLoad)
        return power

    """
    Fit cascade functions
    """

    def get_fit_cascade_model(self, response_var):
        if response_var == 'STW':
            return self.fit_cascade_STW_model
        else:
            return self.fit_cascade_CO2rate_model

    def get_cascade_STW_coeffs(self, timestep=-1):
        psi = self.psi if timestep == -1 else self.psi[:, timestep]
        cos_psi = self.cos_psi if timestep == -1 else self.cos_psi[:, timestep]
        Hs = self.Hs if timestep == -1 else self.Hs[:, timestep]
        Hm = np.polyval([-0.169751, 0.079379, 2.281522], cos_psi)
        w = 0.65
        v0 = np.polyval([0.001246, 0.096691, -1.510412], self.EngLoad)
        amp = np.polyval([3.01237135e-04, -4.95299723e-02, 5.09797323e+00], self.EngLoad)
        offset = np.polyval([0.22808553, -9.47964604], self.EngLoad)
        vInf_m = np.polyval([1.15583940e-02, -2.32489191e+00, 1.81546566e+02], self.EngLoad)
        vInf_w = np.polyval([3.75030852e-03, -4.76203591e-01, 4.35480733e+01], self.EngLoad)  # could be better
        vInf = tanh_up(psi, amp, offset, vInf_m, vInf_w)

        return Hs, v0, vInf, Hm, w

    def fit_cascade_STW_model(self, timestep=-1):
        """
        Function that computes STW with fit cascade on timestep passed by the used.
        If timestep = -1 all timesteps are processed at once.
        Parameters
        ----------
            timestep : (Optional)
        """
        Hs, v0, vInf, Hm, w = self.get_cascade_STW_coeffs(timestep=timestep)

        return logistic_dn(Hs, v0, vInf, Hm, w)

    def get_cascade_CO2rate_coeffs(self, timestep=-1):
        psi = self.psi if timestep == -1 else self.psi[:, timestep]
        Hs = self.Hs if timestep == -1 else self.Hs[:, timestep]
        a_a = np.polyval([1.60089584e-09, -3.62255715e-07, 1.49592272e-05], psi)
        b_a = np.polyval([-2.39188179e-07, 5.39872462e-05, -2.37462401e-03], psi)
        c_a = np.polyval([7.96085979e-06, -1.77155689e-03, 7.95268767e-02], psi)
        a_b = np.polyval([-6.85691645e-09, 1.81881957e-06, -1.34170195e-04], psi)
        b_b = np.polyval([1.08255998e-06, -2.83090092e-04, 2.11706480e-02], psi)
        c_b = np.polyval([-3.95402027e-05, 1.00678060e-02, -7.43173000e-01], psi)
        a = np.polyval([a_a, b_a, c_a], self.EngLoad)
        b = np.polyval([a_b, b_b, c_b], self.EngLoad)
        c = np.polyval([8.487724479717266e-04, -9.168187782396812e-02, 2.976420889954747], self.EngLoad)

        return a, b, c, Hs

    def fit_cascade_CO2rate_model(self, timestep=-1):
        """
        Function that computes CO2rate with fit cascade on timestep passed by the used.
        If timestep = -1 all timesteps are processed at once.
        Parameters
        ----------
            timestep : (Optional)
        """
        a, b, c, Hs = self.get_cascade_CO2rate_coeffs(timestep=timestep)
        return np.polyval([a, b, c], Hs)

    def fit_cascade_alltimesteps_model(self, response_var):
        # assign correct fit cascade model
        fit_cascade_model = self.get_fit_cascade_model(response_var)

        return fit_cascade_model()

    def fit_cascade_timestepwise_model(self, response_var):
        # assign correct model CO2rate | STW
        fit_cascade_model = self.get_fit_cascade_model(response_var)

        # check if single tuple in input
        if not np.shape(self.Hs):
            return fit_cascade_model()

        # define number of edges and of timesteps for further reconstruction of CO2rate | STW
        nedges, ntimesteps = np.shape(self.Hs) if len(np.shape(self.Hs)) > 1 else (np.shape(self.Hs)[0], 1)

        # compute first timestep
        timestep = 0
        fit_cascade_results = fit_cascade_model(timestep=timestep).reshape(-1, 1)
        print('fit cascade %s timestep %d/%d done.' % (response_var, timestep + 1, ntimesteps))
        # compute all timesteps and stack horizontally
        for timestep in range(1, ntimesteps):
            fit_cascade_results = np.hstack(
                (fit_cascade_results,
                 fit_cascade_model(timestep=timestep).reshape(-1, 1))
            )
            print('fit cascade %s timestep %d/%d done.' % (response_var, timestep + 1, ntimesteps))

        return fit_cascade_results
